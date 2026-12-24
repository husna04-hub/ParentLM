"""Persistent local ChromaDB vector store service for ParentLM child chunks."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from ..db import validate_document_id, validate_scope_id

logger = logging.getLogger(__name__)

REQUIRED_METADATA_KEYS = frozenset(
    {
        "document_id",
        "document_name",
        "child_chunk_id",
        "parent_chunk_id",
        "page_number",
        "child_index",
        "owner_id",
        "workspace_id",
        "embedding_model",
    }
)


class ChromaStoreError(Exception):
    """Typed error raised when ChromaDB initialization or vector operations fail."""

    def __init__(self, message: str, *, code: str = "chroma_error", status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class IndexedVectorRecord:
    """Single child-chunk vector record retrieved from ChromaDB."""

    id: str
    document: Optional[str]
    metadata: dict[str, Any]
    embedding: Optional[list[float]] = None


@dataclass(frozen=True)
class SimilarityMatch:
    """Single candidate match returned from cosine similarity search."""

    id: str
    document: str
    metadata: dict[str, Any]
    distance: float
    similarity: float


def cosine_distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (`1 - cos`) to cosine similarity (`[-1, 1]`)."""
    val = float(distance)
    if not math.isfinite(val):
        raise ChromaStoreError(
            "ChromaDB returned a non-finite distance value.",
            code="invalid_similarity_distance",
            status_code=500,
        )
    # Clamp only floating-point epsilon overshoot; never inflate weak scores.
    raw = 1.0 - val
    if raw > 1.0:
        return 1.0
    if raw < -1.0:
        return -1.0
    return raw


def build_vector_id(child_chunk_id: str) -> str:
    """Return a stable, deterministic vector ID for a child chunk."""
    cleaned = str(child_chunk_id).strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise ChromaStoreError(
            "Invalid child_chunk_id for deterministic vector ID.",
            code="invalid_vector_id",
            status_code=400,
        )
    return cleaned


def validate_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int | float | bool]:
    """Validate that metadata contains required keys and only Chroma-supported primitive values."""
    missing = REQUIRED_METADATA_KEYS.difference(metadata.keys())
    if missing:
        raise ChromaStoreError(
            f"Vector metadata is missing required keys: {sorted(missing)}",
            code="invalid_vector_metadata",
            status_code=400,
        )

    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            raise ChromaStoreError(
                f"Invalid metadata key: {key!r}",
                code="invalid_vector_metadata",
                status_code=400,
            )
        if not isinstance(value, (str, int, float, bool)):
            raise ChromaStoreError(
                f"Metadata field '{key}' has unsupported type {type(value).__name__}; "
                "only str, int, float, and bool are allowed.",
                code="invalid_vector_metadata",
                status_code=400,
            )
        cleaned[key] = value
    return cleaned


def _build_where_filter(
    document_id: str,
    *,
    owner_id: Optional[str] = None,
    workspace_id: Optional[str] = None,
) -> dict[str, Any]:
    doc_id = validate_document_id(document_id)
    clauses: list[dict[str, Any]] = [{"document_id": doc_id}]
    if owner_id is not None:
        clauses.append({"owner_id": validate_scope_id(owner_id, field_name="owner_id")})
    if workspace_id is not None:
        clauses.append({"workspace_id": validate_scope_id(workspace_id, field_name="workspace_id")})
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class ChromaVectorStore:
    """Manages one persistent ChromaDB collection using cosine distance."""

    def __init__(
        self,
        persist_dir: Path,
        *,
        collection_name: str = "parentlm_chunks",
        distance_metric: str = "cosine",
    ) -> None:
        if distance_metric != "cosine":
            raise ChromaStoreError(
                f"Unsupported distance metric '{distance_metric}'. Only 'cosine' is allowed.",
                code="invalid_distance_metric",
                status_code=400,
            )
        self._persist_dir = Path(persist_dir).resolve()
        self._collection_name = str(collection_name).strip()
        self._distance_metric = distance_metric
        self._client: Optional[Any] = None
        self._collection: Optional[Any] = None

    @property
    def persist_dir(self) -> Path:
        return self._persist_dir

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def distance_metric(self) -> str:
        return self._distance_metric

    def initialize(self) -> None:
        """Create or reopen the persistent client and cosine collection."""
        if self._collection is not None:
            return
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._persist_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(self._persist_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            collection = client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": self._distance_metric},
            )
        except Exception as exc:
            raise ChromaStoreError(
                f"Failed to initialize persistent ChromaDB collection '{self._collection_name}'.",
                code="chroma_init_failed",
                status_code=500,
            ) from exc

        existing_meta = collection.metadata or {}
        existing_space = existing_meta.get("hnsw:space")
        if existing_space is not None and existing_space != self._distance_metric:
            raise ChromaStoreError(
                f"Existing collection '{self._collection_name}' uses metric '{existing_space}', "
                f"expected '{self._distance_metric}'.",
                code="chroma_metric_mismatch",
                status_code=500,
            )

        self._client = client
        self._collection = collection
        logger.info(
            "Initialized ChromaDB collection=%s metric=%s path=%s",
            self._collection_name,
            self._distance_metric,
            self._persist_dir,
        )

    def _get_collection(self) -> Any:
        if self._collection is None:
            self.initialize()
        assert self._collection is not None
        return self._collection

    def upsert_vectors(
        self,
        *,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]],
    ) -> int:
        """Idempotently upsert child-chunk vectors and primitive metadata into ChromaDB."""
        count = len(ids)
        if not (count == len(embeddings) == len(documents) == len(metadatas)):
            raise ChromaStoreError(
                "Vector upsert inputs (ids, embeddings, documents, metadatas) must have equal lengths.",
                code="invalid_upsert_payload",
                status_code=400,
            )
        if count == 0:
            return 0

        safe_ids = [build_vector_id(vid) for vid in ids]
        if len(set(safe_ids)) != count:
            raise ChromaStoreError(
                "Duplicate vector IDs detected in upsert batch.",
                code="duplicate_vector_ids",
                status_code=400,
            )

        safe_metadatas = [validate_metadata(meta) for meta in metadatas]
        safe_docs = [str(doc) for doc in documents]
        safe_embeddings = [[float(v) for v in vec] for vec in embeddings]

        collection = self._get_collection()
        try:
            collection.upsert(
                ids=safe_ids,
                embeddings=safe_embeddings,
                documents=safe_docs,
                metadatas=safe_metadatas,
            )
        except ChromaStoreError:
            raise
        except Exception as exc:
            raise ChromaStoreError(
                "Failed to upsert vectors into ChromaDB.",
                code="chroma_upsert_failed",
                status_code=500,
            ) from exc

        logger.info(
            "Upserted vectors collection=%s count=%d",
            self._collection_name,
            count,
        )
        return count

    def get_document_vectors(
        self,
        document_id: str,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        include_documents: bool = True,
        include_embeddings: bool = False,
    ) -> list[IndexedVectorRecord]:
        """Retrieve indexed vector records for a single document (with optional scope filter)."""
        where_filter = _build_where_filter(
            document_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
        )
        include: list[str] = ["metadatas"]
        if include_documents:
            include.append("documents")
        if include_embeddings:
            include.append("embeddings")

        collection = self._get_collection()
        try:
            result = collection.get(where=where_filter, include=include)
        except Exception as exc:
            raise ChromaStoreError(
                "Failed to retrieve vectors from ChromaDB.",
                code="chroma_get_failed",
                status_code=500,
            ) from exc

        raw_ids = result.get("ids") or []
        raw_docs = result.get("documents") if include_documents else None
        raw_metas = result.get("metadatas") or []
        raw_embs = result.get("embeddings") if include_embeddings else None

        records: list[IndexedVectorRecord] = []
        for idx, vid in enumerate(raw_ids):
            meta = dict(raw_metas[idx]) if idx < len(raw_metas) and raw_metas[idx] is not None else {}
            doc_text = raw_docs[idx] if raw_docs is not None and idx < len(raw_docs) else None
            emb_vec: Optional[list[float]] = None
            if raw_embs is not None and idx < len(raw_embs) and raw_embs[idx] is not None:
                raw_e = raw_embs[idx]
                emb_vec = [float(x) for x in (raw_e.tolist() if hasattr(raw_e, "tolist") else raw_e)]
            records.append(
                IndexedVectorRecord(
                    id=str(vid),
                    document=doc_text,
                    metadata=meta,
                    embedding=emb_vec,
                )
            )

        records.sort(key=lambda r: (int(r.metadata.get("page_number", 0)), int(r.metadata.get("child_index", 0)), r.id))
        return records

    def count_document_vectors(
        self,
        document_id: str,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> int:
        """Return number of indexed vectors currently stored for a document."""
        records = self.get_document_vectors(
            document_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
            include_documents=False,
            include_embeddings=False,
        )
        return len(records)

    def get_document_indexing_status(
        self,
        document_id: str,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Inspect indexing state of a document inside ChromaDB."""
        doc_id = validate_document_id(document_id)
        records = self.get_document_vectors(
            doc_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
            include_documents=False,
            include_embeddings=False,
        )
        models = sorted({str(r.metadata.get("embedding_model")) for r in records if r.metadata.get("embedding_model")})
        return {
            "document_id": doc_id,
            "indexed": len(records) > 0,
            "vector_count": len(records),
            "vector_ids": [r.id for r in records],
            "embedding_models": models,
        }

    def delete_document_vectors(
        self,
        document_id: str,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> int:
        """Delete all vectors belonging to a document (with optional owner/workspace filter)."""
        where_filter = _build_where_filter(
            document_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
        )
        existing = self.get_document_vectors(
            document_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
            include_documents=False,
            include_embeddings=False,
        )
        if not existing:
            return 0

        collection = self._get_collection()
        try:
            collection.delete(where=where_filter)
        except Exception as exc:
            raise ChromaStoreError(
                "Failed to delete document vectors from ChromaDB.",
                code="chroma_delete_failed",
                status_code=500,
            ) from exc

        logger.info(
            "Deleted document vectors collection=%s document_id=%s count=%d",
            self._collection_name,
            document_id,
            len(existing),
        )
        return len(existing)

    def delete_vectors_by_ids(self, ids: Sequence[str]) -> int:
        """Delete specific vector IDs from the collection."""
        safe_ids = [build_vector_id(vid) for vid in ids if vid]
        if not safe_ids:
            return 0

        collection = self._get_collection()
        try:
            collection.delete(ids=safe_ids)
        except Exception as exc:
            raise ChromaStoreError(
                "Failed to delete stale vectors from ChromaDB.",
                code="chroma_delete_failed",
                status_code=500,
            ) from exc

        logger.info(
            "Deleted specific vectors collection=%s count=%d",
            self._collection_name,
            len(safe_ids),
        )
        return len(safe_ids)

    def verify_document_vectors(
        self,
        document_id: str,
        *,
        expected_ids: Sequence[str],
        expected_model: str,
        owner_id: str,
        workspace_id: str,
    ) -> bool:
        """Verify stored ChromaDB vectors match expected IDs and core metadata."""
        doc_id = validate_document_id(document_id)
        expected_set = {build_vector_id(vid) for vid in expected_ids}
        records = self.get_document_vectors(
            doc_id,
            owner_id=owner_id,
            workspace_id=workspace_id,
            include_documents=False,
            include_embeddings=False,
        )
        actual_set = {r.id for r in records}
        if actual_set != expected_set:
            return False

        for record in records:
            meta = record.metadata
            if meta.get("document_id") != doc_id:
                return False
            if meta.get("owner_id") != owner_id or meta.get("workspace_id") != workspace_id:
                return False
            if meta.get("embedding_model") != expected_model:
                return False
            if not meta.get("parent_chunk_id") or not meta.get("child_chunk_id"):
                return False
            if int(meta.get("page_number", 0)) < 1:
                return False
        return True

    def collection_count(self) -> int:
        """Return total number of vectors across all documents in the collection."""
        collection = self._get_collection()
        try:
            return int(collection.count())
        except Exception as exc:
            raise ChromaStoreError(
                "Failed to count ChromaDB collection vectors.",
                code="chroma_count_failed",
                status_code=500,
            ) from exc

    def query_similar_vectors(
        self,
        *,
        query_embedding: Sequence[float],
        n_results: int,
        owner_id: str,
        workspace_id: str,
        document_ids: Optional[Sequence[str]] = None,
    ) -> list[SimilarityMatch]:
        """Search the cosine collection with mandatory owner/workspace scoping."""
        if n_results <= 0:
            raise ChromaStoreError(
                "n_results must be a positive integer.",
                code="invalid_query_params",
                status_code=400,
            )
        if not query_embedding:
            raise ChromaStoreError(
                "query_embedding cannot be empty.",
                code="invalid_query_embedding",
                status_code=400,
            )

        safe_owner = validate_scope_id(owner_id, field_name="owner_id")
        safe_workspace = validate_scope_id(workspace_id, field_name="workspace_id")
        clauses: list[dict[str, Any]] = [
            {"owner_id": safe_owner},
            {"workspace_id": safe_workspace},
        ]
        if document_ids is not None:
            safe_doc_ids = [validate_document_id(doc_id) for doc_id in document_ids]
            if not safe_doc_ids:
                return []
            if len(safe_doc_ids) == 1:
                clauses.append({"document_id": safe_doc_ids[0]})
            else:
                clauses.append({"document_id": {"$in": safe_doc_ids}})

        where_filter: dict[str, Any] = {"$and": clauses}

        total = self.collection_count()
        if total == 0:
            return []
        effective_n = min(int(n_results), total)

        safe_embedding = [float(v) for v in query_embedding]
        collection = self._get_collection()
        try:
            raw = collection.query(
                query_embeddings=[safe_embedding],
                n_results=effective_n,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise ChromaStoreError(
                "Failed to query vectors from ChromaDB.",
                code="chroma_query_failed",
                status_code=500,
            ) from exc

        ids_lists = raw.get("ids") or []
        docs_lists = raw.get("documents") or []
        metas_lists = raw.get("metadatas") or []
        dists_lists = raw.get("distances") or []

        if not ids_lists or not ids_lists[0]:
            return []

        ids = ids_lists[0]
        docs = docs_lists[0] if docs_lists else []
        metas = metas_lists[0] if metas_lists else []
        dists = dists_lists[0] if dists_lists else []

        matches: list[SimilarityMatch] = []
        for idx, vid in enumerate(ids):
            if idx >= len(dists):
                continue
            dist = float(dists[idx])
            sim = cosine_distance_to_similarity(dist)
            meta = dict(metas[idx]) if idx < len(metas) and metas[idx] is not None else {}
            doc_text = str(docs[idx]) if idx < len(docs) and docs[idx] is not None else ""
            matches.append(
                SimilarityMatch(
                    id=str(vid),
                    document=doc_text,
                    metadata=meta,
                    distance=max(0.0, min(2.0, dist)),
                    similarity=sim,
                )
            )

        matches.sort(key=lambda m: (-m.similarity, m.id))
        logger.info(
            "Queried ChromaDB collection=%s requested=%d returned=%d",
            self._collection_name,
            n_results,
            len(matches),
        )
        return matches

    def close(self) -> None:
        """Release references to the ChromaDB client and collection cleanly."""
        self._collection = None
        self._client = None
