"""SQLite persistence layer for ParentLM document metadata and chunk relationships."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional, Sequence
from uuid import UUID

from .schemas.documents import (
    ChildChunkRecord,
    DocumentRecord,
    DocumentStatus,
    ParentChunkRecord,
    ProcessingStage,
)

DEFAULT_OWNER_ID = "local"
DEFAULT_WORKSPACE_ID = "default"

_SAFE_SCOPE_ID_RE = re.compile(r"^[a-zA-Z0-9._:-]{1,64}$")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    id                         TEXT PRIMARY KEY,
    owner_id                   TEXT NOT NULL DEFAULT 'local',
    workspace_id               TEXT NOT NULL DEFAULT 'default',
    original_name              TEXT NOT NULL,
    stored_name                TEXT NOT NULL UNIQUE,
    content_type               TEXT NOT NULL,
    file_ext                   TEXT NOT NULL,
    file_size_bytes            INTEGER NOT NULL CHECK (file_size_bytes >= 0),
    sha256_hash                TEXT NOT NULL,
    status                     TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
    stage                      TEXT CHECK (stage IN ('queued', 'extracting', 'chunking', 'embedding', 'completed', 'failed') OR stage IS NULL),
    page_count                 INTEGER NOT NULL DEFAULT 0 CHECK (page_count >= 0),
    parent_chunk_count         INTEGER NOT NULL DEFAULT 0 CHECK (parent_chunk_count >= 0),
    child_chunk_count          INTEGER NOT NULL DEFAULT 0 CHECK (child_chunk_count >= 0),
    embedding_model            TEXT,
    child_chunk_tokens         INTEGER,
    child_chunk_overlap_tokens INTEGER,
    parent_chunk_tokens        INTEGER,
    error_code                 TEXT,
    error_message              TEXT,
    created_at                 TEXT NOT NULL,
    updated_at                 TEXT NOT NULL,
    indexed_at                 TEXT
);

CREATE INDEX IF NOT EXISTS idx_documents_status ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256_hash);
CREATE INDEX IF NOT EXISTS idx_documents_owner_workspace ON documents(owner_id, workspace_id);
CREATE INDEX IF NOT EXISTS idx_documents_created_at ON documents(created_at DESC);

CREATE TABLE IF NOT EXISTS parent_chunks (
    id            TEXT PRIMARY KEY,
    document_id   TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    document_name TEXT NOT NULL,
    page_number   INTEGER NOT NULL CHECK (page_number >= 1),
    parent_index  INTEGER NOT NULL CHECK (parent_index >= 0),
    token_count   INTEGER NOT NULL CHECK (token_count >= 0),
    char_count    INTEGER NOT NULL CHECK (char_count >= 0),
    content       TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc_page ON parent_chunks(document_id, page_number);

CREATE TABLE IF NOT EXISTS child_chunks (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_chunk_id TEXT NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
    document_name   TEXT NOT NULL,
    page_number     INTEGER NOT NULL CHECK (page_number >= 1),
    child_index     INTEGER NOT NULL CHECK (child_index >= 0),
    token_count     INTEGER NOT NULL CHECK (token_count >= 0),
    char_start      INTEGER NOT NULL CHECK (char_start >= 0),
    char_end        INTEGER NOT NULL CHECK (char_end >= 0),
    char_count      INTEGER NOT NULL CHECK (char_count >= 0),
    text_preview    TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_child_chunks_doc_page ON child_chunks(document_id, page_number);
CREATE INDEX IF NOT EXISTS idx_child_chunks_parent ON child_chunks(parent_chunk_id);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def validate_document_id(document_id: str) -> str:
    """Validate that a document identifier is a canonical UUID4 string."""
    try:
        parsed = UUID(str(document_id).strip(), version=4)
    except (ValueError, AttributeError) as exc:
        raise ValueError("Invalid document ID format.") from exc
    return str(parsed)


def validate_scope_id(value: str, *, field_name: str) -> str:
    """Validate owner_id or workspace_id association metadata."""
    cleaned = str(value).strip()
    if not _SAFE_SCOPE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name} format.")
    return cleaned


def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
    return DocumentRecord(**dict(row))


def _row_to_parent_chunk(row: sqlite3.Row) -> ParentChunkRecord:
    return ParentChunkRecord(**dict(row))


def _row_to_child_chunk(row: sqlite3.Row) -> ChildChunkRecord:
    return ChildChunkRecord(**dict(row))


class DocumentDatabase:
    """Thread-safe SQLite repository closing handles promptly for Windows compatibility."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path).resolve()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create schema tables and indexes idempotently."""
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def create_document(
        self,
        *,
        document_id: str,
        original_name: str,
        stored_name: str,
        content_type: str,
        file_ext: str,
        file_size_bytes: int,
        sha256_hash: str,
        owner_id: str = DEFAULT_OWNER_ID,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        page_count: int = 0,
        status: DocumentStatus = "pending",
        stage: Optional[ProcessingStage] = "queued",
    ) -> DocumentRecord:
        doc_id = validate_document_id(document_id)
        safe_owner = validate_scope_id(owner_id, field_name="owner_id")
        safe_workspace = validate_scope_id(workspace_id, field_name="workspace_id")
        now = utc_now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, owner_id, workspace_id, original_name, stored_name,
                    content_type, file_ext, file_size_bytes, sha256_hash,
                    status, stage, page_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    safe_owner,
                    safe_workspace,
                    original_name,
                    stored_name,
                    content_type,
                    file_ext,
                    file_size_bytes,
                    sha256_hash,
                    status,
                    stage,
                    page_count,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return _row_to_document(row)

    def get_document(
        self,
        document_id: str,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> Optional[DocumentRecord]:
        doc_id = validate_document_id(document_id)
        clauses = ["id = ?"]
        params: list[object] = [doc_id]
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(validate_scope_id(owner_id, field_name="owner_id"))
        if workspace_id is not None:
            clauses.append("workspace_id = ?")
            params.append(validate_scope_id(workspace_id, field_name="workspace_id"))

        sql = f"SELECT * FROM documents WHERE {' AND '.join(clauses)}"
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
        return _row_to_document(row) if row is not None else None

    def list_documents(
        self,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        status: Optional[DocumentStatus] = None,
    ) -> list[DocumentRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(validate_scope_id(owner_id, field_name="owner_id"))
        if workspace_id is not None:
            clauses.append("workspace_id = ?")
            params.append(validate_scope_id(workspace_id, field_name="workspace_id"))
        if status is not None:
            clauses.append("status = ?")
            params.append(status)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM documents {where} ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_document(row) for row in rows]

    def find_document_by_hash(
        self,
        sha256_hash: str,
        *,
        owner_id: str = DEFAULT_OWNER_ID,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> Optional[DocumentRecord]:
        safe_owner = validate_scope_id(owner_id, field_name="owner_id")
        safe_workspace = validate_scope_id(workspace_id, field_name="workspace_id")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE sha256_hash = ? AND owner_id = ? AND workspace_id = ?
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (sha256_hash, safe_owner, safe_workspace),
            ).fetchone()
        return _row_to_document(row) if row is not None else None

    def count_documents(
        self,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        status: Optional[DocumentStatus] = None,
    ) -> int:
        clauses: list[str] = []
        params: list[object] = []
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(validate_scope_id(owner_id, field_name="owner_id"))
        if workspace_id is not None:
            clauses.append("workspace_id = ?")
            params.append(validate_scope_id(workspace_id, field_name="workspace_id"))
        if status is not None:
            clauses.append("status = ?")
            params.append(status)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM documents {where}", params).fetchone()
        return int(row["cnt"])

    def update_document_status(
        self,
        document_id: str,
        *,
        status: DocumentStatus,
        stage: Optional[ProcessingStage] = None,
        page_count: Optional[int] = None,
        parent_chunk_count: Optional[int] = None,
        child_chunk_count: Optional[int] = None,
        embedding_model: Optional[str] = None,
        child_chunk_tokens: Optional[int] = None,
        child_chunk_overlap_tokens: Optional[int] = None,
        parent_chunk_tokens: Optional[int] = None,
        error_code: Optional[str] = None,
        error_message: Optional[str] = None,
        indexed_at: Optional[str] = None,
    ) -> Optional[DocumentRecord]:
        doc_id = validate_document_id(document_id)
        now = utc_now_iso()

        updates = ["status = ?", "updated_at = ?", "error_code = ?", "error_message = ?"]
        params: list[object] = [status, now, error_code, error_message]

        if stage is not None:
            updates.append("stage = ?")
            params.append(stage)
        if page_count is not None:
            updates.append("page_count = ?")
            params.append(page_count)
        if parent_chunk_count is not None:
            updates.append("parent_chunk_count = ?")
            params.append(parent_chunk_count)
        if child_chunk_count is not None:
            updates.append("child_chunk_count = ?")
            params.append(child_chunk_count)
        if embedding_model is not None:
            updates.append("embedding_model = ?")
            params.append(embedding_model)
        if child_chunk_tokens is not None:
            updates.append("child_chunk_tokens = ?")
            params.append(child_chunk_tokens)
        if child_chunk_overlap_tokens is not None:
            updates.append("child_chunk_overlap_tokens = ?")
            params.append(child_chunk_overlap_tokens)
        if parent_chunk_tokens is not None:
            updates.append("parent_chunk_tokens = ?")
            params.append(parent_chunk_tokens)
        if indexed_at is not None:
            updates.append("indexed_at = ?")
            params.append(indexed_at)

        params.append(doc_id)
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE documents SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return _row_to_document(row)

    def recover_interrupted_documents(self) -> int:
        """Mark documents left in pending/processing state after a crash as failed and clear partial chunks."""
        now = utc_now_iso()
        with self._connect() as conn:
            interrupted_rows = conn.execute(
                "SELECT id FROM documents WHERE status IN ('pending', 'processing')"
            ).fetchall()
            interrupted_ids = [str(row["id"]) for row in interrupted_rows]
            if not interrupted_ids:
                return 0

            placeholders = ",".join("?" for _ in interrupted_ids)
            conn.execute(
                f"DELETE FROM child_chunks WHERE document_id IN ({placeholders})",
                interrupted_ids,
            )
            conn.execute(
                f"DELETE FROM parent_chunks WHERE document_id IN ({placeholders})",
                interrupted_ids,
            )
            cursor = conn.execute(
                f"""
                UPDATE documents
                SET status = 'failed',
                    stage = 'failed',
                    parent_chunk_count = 0,
                    child_chunk_count = 0,
                    error_code = 'interrupted',
                    error_message = 'Processing was interrupted before completion. Please re-index this document.',
                    updated_at = ?
                WHERE id IN ({placeholders})
                """,
                [now, *interrupted_ids],
            )
            return int(cursor.rowcount)

    def replace_document_chunks(
        self,
        document_id: str,
        parent_chunks: Sequence[object],
        child_chunks: Sequence[object],
    ) -> None:
        """Atomically replace all parent and child chunks for a document in one transaction."""
        doc_id = validate_document_id(document_id)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM child_chunks WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM parent_chunks WHERE document_id = ?", (doc_id,))

            conn.executemany(
                """
                INSERT INTO parent_chunks (
                    id, document_id, document_name, page_number, parent_index,
                    token_count, char_count, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.id,
                        doc_id,
                        p.document_name,
                        p.page_number,
                        p.parent_index,
                        p.token_count,
                        p.char_count,
                        p.content,
                        now,
                    )
                    for p in parent_chunks
                ],
            )

            conn.executemany(
                """
                INSERT INTO child_chunks (
                    id, document_id, parent_chunk_id, document_name, page_number,
                    child_index, token_count, char_start, char_end, char_count,
                    text_preview, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.id,
                        doc_id,
                        c.parent_chunk_id,
                        c.document_name,
                        c.page_number,
                        c.child_index,
                        c.token_count,
                        c.char_start,
                        c.char_end,
                        c.char_count,
                        c.text_preview,
                        now,
                    )
                    for c in child_chunks
                ],
            )

    def commit_processed_chunks(
        self,
        document_id: str,
        *,
        parent_chunks: Sequence[object],
        child_chunks: Sequence[object],
        page_count: int,
        embedding_model: Optional[str] = None,
        child_chunk_tokens: Optional[int] = None,
        child_chunk_overlap_tokens: Optional[int] = None,
        parent_chunk_tokens: Optional[int] = None,
        status: DocumentStatus = "pending",
        stage: ProcessingStage = "embedding",
    ) -> Optional[DocumentRecord]:
        """Atomically replace chunks and update document metadata/status in one transaction."""
        doc_id = validate_document_id(document_id)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM child_chunks WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM parent_chunks WHERE document_id = ?", (doc_id,))

            conn.executemany(
                """
                INSERT INTO parent_chunks (
                    id, document_id, document_name, page_number, parent_index,
                    token_count, char_count, content, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.id,
                        doc_id,
                        p.document_name,
                        p.page_number,
                        p.parent_index,
                        p.token_count,
                        p.char_count,
                        p.content,
                        now,
                    )
                    for p in parent_chunks
                ],
            )

            conn.executemany(
                """
                INSERT INTO child_chunks (
                    id, document_id, parent_chunk_id, document_name, page_number,
                    child_index, token_count, char_start, char_end, char_count,
                    text_preview, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.id,
                        doc_id,
                        c.parent_chunk_id,
                        c.document_name,
                        c.page_number,
                        c.child_index,
                        c.token_count,
                        c.char_start,
                        c.char_end,
                        c.char_count,
                        c.text_preview,
                        now,
                    )
                    for c in child_chunks
                ],
            )

            cursor = conn.execute(
                """
                UPDATE documents
                SET status = ?,
                    stage = ?,
                    page_count = ?,
                    parent_chunk_count = ?,
                    child_chunk_count = ?,
                    embedding_model = ?,
                    child_chunk_tokens = ?,
                    child_chunk_overlap_tokens = ?,
                    parent_chunk_tokens = ?,
                    error_code = NULL,
                    error_message = NULL,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    stage,
                    page_count,
                    len(parent_chunks),
                    len(child_chunks),
                    embedding_model,
                    child_chunk_tokens,
                    child_chunk_overlap_tokens,
                    parent_chunk_tokens,
                    now,
                    doc_id,
                ),
            )
            if cursor.rowcount == 0:
                raise ValueError(f"Document '{doc_id}' was deleted during processing.")
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return _row_to_document(row)

    def fail_document_processing(
        self,
        document_id: str,
        *,
        error_code: str,
        error_message: str,
    ) -> Optional[DocumentRecord]:
        """Atomically clear partial chunks and mark a document as failed."""
        doc_id = validate_document_id(document_id)
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM child_chunks WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM parent_chunks WHERE document_id = ?", (doc_id,))
            cursor = conn.execute(
                """
                UPDATE documents
                SET status = 'failed',
                    stage = 'failed',
                    parent_chunk_count = 0,
                    child_chunk_count = 0,
                    error_code = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (error_code, error_message, now, doc_id),
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return _row_to_document(row)

    def delete_document_chunks(self, document_id: str) -> None:
        """Remove all parent and child chunks for a document (keeps the document row)."""
        doc_id = validate_document_id(document_id)
        with self._connect() as conn:
            conn.execute("DELETE FROM child_chunks WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM parent_chunks WHERE document_id = ?", (doc_id,))

    def get_parent_chunk(self, parent_chunk_id: str) -> Optional[ParentChunkRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM parent_chunks WHERE id = ?",
                (str(parent_chunk_id),),
            ).fetchone()
        return _row_to_parent_chunk(row) if row is not None else None

    def get_child_chunk(self, child_chunk_id: str) -> Optional[ChildChunkRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM child_chunks WHERE id = ?",
                (str(child_chunk_id),),
            ).fetchone()
        return _row_to_child_chunk(row) if row is not None else None

    def delete_document(
        self,
        document_id: str,
        *,
        owner_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
    ) -> bool:
        doc_id = validate_document_id(document_id)
        clauses = ["id = ?"]
        params: list[object] = [doc_id]
        if owner_id is not None:
            clauses.append("owner_id = ?")
            params.append(validate_scope_id(owner_id, field_name="owner_id"))
        if workspace_id is not None:
            clauses.append("workspace_id = ?")
            params.append(validate_scope_id(workspace_id, field_name="workspace_id"))

        with self._connect() as conn:
            cursor = conn.execute(
                f"DELETE FROM documents WHERE {' AND '.join(clauses)}",
                params,
            )
            return cursor.rowcount > 0

    def list_parent_chunks(self, document_id: str) -> list[ParentChunkRecord]:
        doc_id = validate_document_id(document_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM parent_chunks WHERE document_id = ? ORDER BY page_number, parent_index",
                (doc_id,),
            ).fetchall()
        return [_row_to_parent_chunk(row) for row in rows]

    def list_child_chunks(self, document_id: str) -> list[ChildChunkRecord]:
        doc_id = validate_document_id(document_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM child_chunks WHERE document_id = ? ORDER BY page_number, child_index",
                (doc_id,),
            ).fetchall()
        return [_row_to_child_chunk(row) for row in rows]

    def list_table_names(self) -> set[str]:
        """Return user table names present in the SQLite database."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        return {str(row["name"]) for row in rows}
