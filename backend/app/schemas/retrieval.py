"""Pydantic schemas for semantic retrieval, parent expansion, and RAG context construction."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class CitationMetadata(BaseModel):
    """Structured source attribution for an expanded parent context."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    parent_chunk_id: str
    child_chunk_ids: list[str]
    similarity_score: float = Field(..., ge=-1.0, le=1.0)


class RetrievedChildChunk(BaseModel):
    """Individual child chunk match returned from ChromaDB after filtering."""

    model_config = ConfigDict(extra="forbid")

    child_chunk_id: str
    parent_chunk_id: str
    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    child_index: int = Field(..., ge=0)
    owner_id: str
    workspace_id: str
    embedding_model: str
    cosine_distance: float = Field(..., ge=0.0, le=2.0)
    similarity_score: float = Field(..., ge=-1.0, le=1.0)
    text: str


class ExpandedParentContext(BaseModel):
    """Deduplicated SQLite parent chunk expanded from one or more relevant children."""

    model_config = ConfigDict(extra="forbid")

    parent_chunk_id: str
    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    parent_index: int = Field(..., ge=0)
    token_count: int = Field(..., ge=0)
    char_count: int = Field(..., ge=0)
    content: str
    best_similarity_score: float = Field(..., ge=-1.0, le=1.0)
    supporting_child_ids: list[str]
    supporting_child_count: int = Field(..., ge=1)
    citation: CitationMetadata


class RetrievalResult(BaseModel):
    """Complete result of semantic search, relevance filtering, and parent expansion."""

    model_config = ConfigDict(extra="forbid")

    query: str
    owner_id: str
    workspace_id: str
    document_ids_filter: Optional[list[str]] = None
    embedding_model: str
    min_similarity: float = Field(..., ge=0.0, le=1.0)
    candidate_k: int = Field(..., ge=1)
    top_k: int = Field(..., ge=1)
    candidate_count: int = Field(..., ge=0)
    relevant_child_count: int = Field(..., ge=0)
    unique_parent_count: int = Field(..., ge=0)
    filtered_out_count: int = Field(..., ge=0)
    skipped_non_ready_count: int = Field(..., ge=0)
    skipped_invalid_count: int = Field(..., ge=0)
    has_sufficient_evidence: bool
    children: list[RetrievedChildChunk] = Field(default_factory=list)
    parents: list[ExpandedParentContext] = Field(default_factory=list)


class ContextBlock(BaseModel):
    """Single formatted source block included in constructed RAG context."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(..., ge=1)
    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    parent_chunk_id: str
    supporting_child_ids: list[str]
    similarity_score: float = Field(..., ge=-1.0, le=1.0)
    text: str
    char_count: int = Field(..., ge=0)
    truncated: bool = False


class BuiltContext(BaseModel):
    """Structured grounded context prepared for downstream answer generation."""

    model_config = ConfigDict(extra="forbid")

    query: str
    context_text: str
    blocks: list[ContextBlock] = Field(default_factory=list)
    citations: list[CitationMetadata] = Field(default_factory=list)
    total_chars: int = Field(..., ge=0)
    max_context_chars: int = Field(..., ge=1)
    included_parent_count: int = Field(..., ge=0)
    dropped_parent_count: int = Field(..., ge=0)
    deduplicated_parent_count: int = Field(..., ge=0)
    has_sufficient_evidence: bool
    truncated: bool = False
