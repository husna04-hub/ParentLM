"""Chat API request and response schemas."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .retrieval import CitationMetadata

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class DocumentPayload(BaseModel):
    """Extracted text content for an uploaded document."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=255)
    content: str = Field(default="", max_length=1_000_000)
    content_type: Optional[str] = Field(default=None, max_length=120)

    @field_validator("name")
    @classmethod
    def sanitize_name(cls, value: str) -> str:
        cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
        if not cleaned:
            raise ValueError("Document name cannot be empty.")
        return cleaned

    @field_validator("content")
    @classmethod
    def strip_null_bytes(cls, value: str) -> str:
        return value.replace("\x00", "")


class ChatTurn(BaseModel):
    """A single prior message in the conversation history."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "model"]
    text: str = Field(..., min_length=1, max_length=50_000)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        cleaned = value.replace("\x00", "").strip()
        if not cleaned:
            raise ValueError("History message text cannot be empty.")
        return cleaned


class ChatRequest(BaseModel):
    """Validated payload sent from the frontend to POST /api/chat."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=20_000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=200)
    documents: list[DocumentPayload] = Field(default_factory=list, max_length=100)
    document_ids: Optional[list[str]] = Field(default=None, max_length=100)
    owner_id: str = Field(default="local", min_length=1, max_length=64)
    workspace_id: str = Field(default="default", min_length=1, max_length=64)
    use_rag: Optional[bool] = None

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        cleaned = value.replace("\x00", "").strip()
        if not cleaned:
            raise ValueError("Message cannot be empty or whitespace.")
        return cleaned


class ChatResponse(BaseModel):
    """Successful response returned by POST /api/chat."""

    model_config = ConfigDict(extra="forbid")

    reply: str
    model: str
    attempts: int = Field(..., ge=1)
    citations: list[CitationMetadata] = Field(default_factory=list)
    rag_used: bool = False
    has_sufficient_evidence: Optional[bool] = None


class ErrorResponse(BaseModel):
    """Structured, safe error payload returned to clients."""

    model_config = ConfigDict(extra="forbid")

    detail: str
    code: str
    retryable: bool = False
