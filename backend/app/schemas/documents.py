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


class DocumentSummary(BaseModel):
    """Public API representation of an uploaded document (excludes internal storage paths/names)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    owner_id: str
    workspace_id: str
    original_name: str
    content_type: str
    file_ext: str
    file_size_bytes: int = Field(..., ge=0)
    status: DocumentStatus
    stage: Optional[ProcessingStage] = None
    page_count: int = Field(default=0, ge=0)
    parent_chunk_count: int = Field(default=0, ge=0)
    child_chunk_count: int = Field(default=0, ge=0)
    embedding_model: Optional[str] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    created_at: str
    updated_at: str
    indexed_at: Optional[str] = None

    @classmethod
    def from_record(cls, record: DocumentRecord) -> "DocumentSummary":
        """Build a safe client-facing summary from a persistent DocumentRecord."""
        return cls(
            id=record.id,
            owner_id=record.owner_id,
            workspace_id=record.workspace_id,
            original_name=record.original_name,
            content_type=record.content_type,
            file_ext=record.file_ext,
            file_size_bytes=record.file_size_bytes,
            status=record.status,
            stage=record.stage,
            page_count=record.page_count,
            parent_chunk_count=record.parent_chunk_count,
            child_chunk_count=record.child_chunk_count,
            embedding_model=record.embedding_model,
            error_code=record.error_code,
            error_message=record.error_message,
            created_at=record.created_at,
            updated_at=record.updated_at,
            indexed_at=record.indexed_at,
        )


class DocumentUploadResponse(BaseModel):
    """Response returned after uploading or re-indexing a document."""

    model_config = ConfigDict(extra="forbid")

    document: DocumentSummary
    duplicate: bool = False
    vector_count: int = Field(default=0, ge=0)
    message: Optional[str] = None


class DocumentListResponse(BaseModel):
    """Response listing documents within an owner/workspace scope."""

    model_config = ConfigDict(extra="forbid")

    documents: list[DocumentSummary]
    total: int = Field(..., ge=0)


class DocumentDeleteResponse(BaseModel):
    """Response confirming safe cleanup after document deletion."""

    model_config = ConfigDict(extra="forbid")

    id: str
    deleted: bool
    vectors_deleted: int = Field(default=0, ge=0)
    file_deleted: bool = False
