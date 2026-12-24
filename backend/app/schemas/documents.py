"""Pydantic schemas for persistent document metadata and chunk relationships."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

DocumentStatus = Literal["pending", "processing", "ready", "failed"]
ProcessingStage = Literal["queued", "extracting", "chunking", "embedding", "completed", "failed"]


class DocumentRecord(BaseModel):
    """Persistent metadata record for an uploaded document."""

    model_config = ConfigDict(extra="forbid")

    id: str
    owner_id: str = "local"
    workspace_id: str = "default"
    original_name: str
    stored_name: str
    content_type: str
    file_ext: str
    file_size_bytes: int = Field(..., ge=0)
    sha256_hash: str
    status: DocumentStatus
    stage: Optional[ProcessingStage] = None
    page_count: int = Field(default=0, ge=0)
    parent_chunk_count: int = Field(default=0, ge=0)
    child_chunk_count: int = Field(default=0, ge=0)
    embedding_model: Optional[str] = None
    child_chunk_tokens: Optional[int] = None
    child_chunk_overlap_tokens: Optional[int] = None
    parent_chunk_tokens: Optional[int] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    created_at: str
    updated_at: str
    indexed_at: Optional[str] = None


class ParentChunkRecord(BaseModel):
    """Persistent parent context window record (up to 1,000 tokens)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    parent_index: int = Field(..., ge=0)
    token_count: int = Field(..., ge=0)
    char_count: int = Field(..., ge=0)
    content: str
    created_at: str


class ChildChunkRecord(BaseModel):
    """Persistent child chunk record (embedded, <= 512 tokens)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    document_id: str
    parent_chunk_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    child_index: int = Field(..., ge=0)
    token_count: int = Field(..., ge=0)
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., ge=0)
    char_count: int = Field(..., ge=0)
    text_preview: str
    created_at: str
