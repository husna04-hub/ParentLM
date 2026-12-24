"""Local semantic retrieval, relevance filtering, and SQLite parent chunk expansion."""

from __future__ import annotations

import logging
from typing import Optional, Sequence

from ..config import Settings
from ..db import (
    DEFAULT_OWNER_ID,
    DEFAULT_WORKSPACE_ID,
    DocumentDatabase,
    validate_document_id,
    validate_scope_id,
)
from ..schemas.documents import DocumentRecord
from ..schemas.retrieval import (
    CitationMetadata,
    ExpandedParentContext,
    RetrievalResult,
    RetrievedChildChunk,
)
from .chroma_service import ChromaStoreError, ChromaVectorStore
from .embedding_service import EmbeddingError, EmbeddingProvider, LocalEmbeddingService

logger = logging.getLogger(__name__)


class RetrievalError(Exception):
    """Typed error raised when semantic retrieval validation or execution fails."""

    def __init__(self, message: str, *, code: str = "retrieval_error", status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


def _validate_query(query: str) -> str:
    if not isinstance(query, str):
        raise RetrievalError("Query must be a string.", code="invalid_query", status_code=400)
    cleaned = query.replace("\x00", "").strip()
    if not cleaned:
        raise RetrievalError("Query cannot be empty.", code="empty_query", status_code=400)
    return cleaned


def _validate_retrieval_params(
    *,
    candidate_k: int,
    top_k: int,
    min_similarity: float,
) -> None:
    if top_k <= 0:
        raise RetrievalError("top_k must be a positive integer.", code="invalid_top_k", status_code=400)
    if candidate_k <= 0:
        raise RetrievalError("candidate_k must be a positive integer.", code="invalid_candidate_k", status_code=400)
    if candidate_k < top_k:
        raise RetrievalError(
            "candidate_k must be >= top_k.",
            code="invalid_candidate_k",
            status_code=400,
        )
    if not (0.0 <= min_similarity <= 1.0):
        raise RetrievalError(
            "min_similarity must be between 0.0 and 1.0.",
            code="invalid_min_similarity",
            status_code=400,
        )


def embed_query(
    query: str,
    *,
    settings: Settings,
    embedder: Optional[EmbeddingProvider] = None,
) -> tuple[list[float], str]:
    """Embed a single user query using the configured local cached embedding model."""
    cleaned = _validate_query(query)
    embedding_service: EmbeddingProvider = embedder or LocalEmbeddingService(
        settings.embedding_model,
        device="cpu",
        local_files_only=True,
        max_input_tokens=settings.rag_embedding_max_tokens,
    )
    vectors = embedding_service.embed_texts([cleaned], batch_size=1)
    if len(vectors) != 1 or not vectors[0]:
        raise RetrievalError(
            "Query embedding generation returned an invalid result.",
            code="invalid_query_embedding",
            status_code=500,
        )
    return vectors[0], embedding_service.model_name


def _expand_children_to_parents(
    children: Sequence[RetrievedChildChunk],
    *,
    db: DocumentDatabase,
    docs_by_id: dict[str, DocumentRecord],
) -> tuple[list[ExpandedParentContext], int]:
    """Resolve child chunks to unique validated SQLite parent contexts."""
    grouped: dict[str, dict] = {}
    skipped_invalid = 0

    for child in children:
        parent = db.get_parent_chunk(child.parent_chunk_id)
        if parent is None:
            logger.warning(
                "Missing parent chunk in SQLite child_id=%s parent_id=%s",
                child.child_chunk_id,
                child.parent_chunk_id,
            )
            skipped_invalid += 1
            continue

        # Never allow cross-document or cross-page parent expansion.
        if parent.document_id != child.document_id:
            logger.warning(
                "Cross-document parent mismatch blocked child_id=%s child_doc=%s parent_doc=%s",
                child.child_chunk_id,
                child.document_id,
                parent.document_id,
            )
            skipped_invalid += 1
            continue
        if parent.page_number != child.page_number:
            logger.warning(
                "Page mismatch between child and parent blocked child_id=%s child_page=%d parent_page=%d",
                child.child_chunk_id,
                child.page_number,
                parent.page_number,
            )
            skipped_invalid += 1
            continue

        doc = docs_by_id.get(parent.document_id)
        if doc is None or doc.status != "ready":
            skipped_invalid += 1
            continue

        entry = grouped.get(parent.id)
        if entry is None:
            grouped[parent.id] = {
                "parent": parent,
                "doc": doc,
                "best_score": child.similarity_score,
                "child_ids": [child.child_chunk_id],
            }
        else:
            if child.child_chunk_id not in entry["child_ids"]:
                entry["child_ids"].append(child.child_chunk_id)
            if child.similarity_score > entry["best_score"]:
                entry["best_score"] = child.similarity_score

    expanded: list[ExpandedParentContext] = []
    for entry in grouped.values():
        parent = entry["parent"]
        doc = entry["doc"]
        best_score = float(entry["best_score"])
        child_ids = sorted(entry["child_ids"])
        citation = CitationMetadata(
            document_id=doc.id,
            document_name=doc.original_name,
            page_number=parent.page_number,
            parent_chunk_id=parent.id,
            child_chunk_ids=child_ids,
            similarity_score=best_score,
        )
        expanded.append(
            ExpandedParentContext(
                parent_chunk_id=parent.id,
                document_id=doc.id,
                document_name=doc.original_name,
                page_number=parent.page_number,
                parent_index=parent.parent_index,
                token_count=parent.token_count,
                char_count=parent.char_count,
                content=parent.content,
                best_similarity_score=best_score,
                supporting_child_ids=child_ids,
                supporting_child_count=len(child_ids),
                citation=citation,
            )
        )

    expanded.sort(
        key=lambda p: (
            -p.best_similarity_score,
            p.document_id,
            p.page_number,
            p.parent_index,
            p.parent_chunk_id,
        )
    )
    return expanded, skipped_invalid


def retrieve_relevant_context(
    *,
    query: str,
    db: DocumentDatabase,
    vector_store: ChromaVectorStore,
    settings: Settings,
    embedder: Optional[EmbeddingProvider] = None,
    owner_id: str = DEFAULT_OWNER_ID,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
    document_ids: Optional[Sequence[str]] = None,
    candidate_k: Optional[int] = None,
    top_k: Optional[int] = None,
    min_similarity: Optional[float] = None,
) -> RetrievalResult:
    """Embed a query, search ChromaDB, filter weak matches, and expand to SQLite parents."""
    cleaned_query = _validate_query(query)
    safe_owner = validate_scope_id(owner_id, field_name="owner_id")
    safe_workspace = validate_scope_id(workspace_id, field_name="workspace_id")

    safe_doc_filter: Optional[list[str]] = None
    if document_ids is not None:
        safe_doc_filter = sorted({validate_document_id(doc_id) for doc_id in document_ids})

    resolved_top_k = settings.rag_top_k if top_k is None else int(top_k)
    resolved_candidate_k = (
        max(settings.rag_candidate_k, resolved_top_k) if candidate_k is None else int(candidate_k)
    )
    resolved_min_sim = settings.rag_min_similarity if min_similarity is None else float(min_similarity)

    _validate_retrieval_params(
        candidate_k=resolved_candidate_k,
        top_k=resolved_top_k,
        min_similarity=resolved_min_sim,
    )

    if safe_doc_filter is not None and len(safe_doc_filter) == 0:
        model_name = embedder.model_name if embedder is not None else settings.embedding_model
        return RetrievalResult(
            query=cleaned_query,
            owner_id=safe_owner,
            workspace_id=safe_workspace,
            document_ids_filter=[],
            embedding_model=model_name,
            min_similarity=resolved_min_sim,
            candidate_k=resolved_candidate_k,
            top_k=resolved_top_k,
            candidate_count=0,
            relevant_child_count=0,
            unique_parent_count=0,
            filtered_out_count=0,
            skipped_non_ready_count=0,
            skipped_invalid_count=0,
            has_sufficient_evidence=False,
        )

    try:
        query_vector, model_name = embed_query(
            cleaned_query,
            settings=settings,
            embedder=embedder,
        )
        matches = vector_store.query_similar_vectors(
            query_embedding=query_vector,
            n_results=resolved_candidate_k,
            owner_id=safe_owner,
            workspace_id=safe_workspace,
            document_ids=safe_doc_filter,
        )
    except (RetrievalError, EmbeddingError, ChromaStoreError):
        raise
    except Exception as exc:
        raise RetrievalError(
            "An unexpected error occurred during semantic retrieval.",
            code="retrieval_failed",
            status_code=500,
        ) from exc

    docs_by_id: dict[str, Optional[DocumentRecord]] = {}
    valid_children: list[RetrievedChildChunk] = []
    seen_child_ids: set[str] = set()
    skipped_non_ready = 0
    skipped_invalid = 0
    filtered_out = 0

    for match in matches:
        meta = match.metadata
        doc_id = meta.get("document_id")
        parent_chunk_id = meta.get("parent_chunk_id")
        child_chunk_id = meta.get("child_chunk_id") or match.id
        meta_owner = meta.get("owner_id")
        meta_workspace = meta.get("workspace_id")

        # Defense-in-depth scope check in addition to ChromaDB query filter.
        if meta_owner != safe_owner or meta_workspace != safe_workspace:
            skipped_invalid += 1
            continue

        if not doc_id or not parent_chunk_id or not child_chunk_id:
            skipped_invalid += 1
            continue

        try:
            validated_doc_id = validate_document_id(str(doc_id))
        except ValueError:
            skipped_invalid += 1
            continue

        if safe_doc_filter is not None and validated_doc_id not in safe_doc_filter:
            skipped_invalid += 1
            continue

        if child_chunk_id in seen_child_ids:
            continue
        seen_child_ids.add(str(child_chunk_id))

        if validated_doc_id not in docs_by_id:
            docs_by_id[validated_doc_id] = db.get_document(
                validated_doc_id,
                owner_id=safe_owner,
                workspace_id=safe_workspace,
            )
        doc = docs_by_id[validated_doc_id]
        if doc is None or doc.status != "ready":
            skipped_non_ready += 1
            continue

        if match.similarity < resolved_min_sim:
            filtered_out += 1
            continue

        try:
            page_number = int(meta.get("page_number", 0))
            child_index = int(meta.get("child_index", -1))
        except (TypeError, ValueError):
            skipped_invalid += 1
            continue
        if page_number < 1 or child_index < 0:
            skipped_invalid += 1
            continue

        valid_children.append(
            RetrievedChildChunk(
                child_chunk_id=str(child_chunk_id),
                parent_chunk_id=str(parent_chunk_id),
                document_id=doc.id,
                document_name=doc.original_name,
                page_number=page_number,
                child_index=child_index,
                owner_id=safe_owner,
                workspace_id=safe_workspace,
                embedding_model=str(meta.get("embedding_model") or model_name),
                cosine_distance=match.distance,
                similarity_score=match.similarity,
                text=match.document,
            )
        )

    valid_children.sort(
        key=lambda c: (
            -c.similarity_score,
            c.document_id,
            c.page_number,
            c.child_index,
            c.child_chunk_id,
        )
    )
    selected_children = valid_children[:resolved_top_k]

    ready_docs_by_id = {
        doc_id: doc for doc_id, doc in docs_by_id.items() if doc is not None and doc.status == "ready"
    }
    expanded_parents, expansion_skipped = _expand_children_to_parents(
        selected_children,
        db=db,
        docs_by_id=ready_docs_by_id,
    )
    skipped_invalid += expansion_skipped

    # Keep only children whose parent expansion succeeded.
    valid_parent_ids = {p.parent_chunk_id for p in expanded_parents}
    kept_children = [c for c in selected_children if c.parent_chunk_id in valid_parent_ids]
    has_evidence = len(expanded_parents) > 0

    logger.info(
        "Retrieved context candidates=%d relevant_children=%d parents=%d filtered_out=%d skipped_non_ready=%d skipped_invalid=%d has_evidence=%s min_sim=%.3f",
        len(matches),
        len(kept_children),
        len(expanded_parents),
        filtered_out,
        skipped_non_ready,
        skipped_invalid,
        has_evidence,
        resolved_min_sim,
    )
    return RetrievalResult(
        query=cleaned_query,
        owner_id=safe_owner,
        workspace_id=safe_workspace,
        document_ids_filter=safe_doc_filter,
        embedding_model=model_name,
        min_similarity=resolved_min_sim,
        candidate_k=resolved_candidate_k,
        top_k=resolved_top_k,
        candidate_count=len(matches),
        relevant_child_count=len(kept_children),
        unique_parent_count=len(expanded_parents),
        filtered_out_count=filtered_out,
        skipped_non_ready_count=skipped_non_ready,
        skipped_invalid_count=skipped_invalid,
        has_sufficient_evidence=has_evidence,
        children=kept_children,
        parents=expanded_parents,
    )
