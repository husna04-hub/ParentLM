# ParentLM 2.0

ParentLM 2.0 is a local-first, privacy-conscious AI educational assistant for **students and parents**. It accepts academic documents (report cards, syllabi, notes, schedules, CSV grade sheets), indexes them locally using CPU-only embeddings and persistent ChromaDB, and answers grounded questions through a secure FastAPI + Gemini backend with structured page-level citations.

---

## Project Overview

ParentLM 2.0 preserves the clean three-column ParentLM interface (`Sources` | `Document Viewer` | `Chat`) while providing:

- **Secure local document persistence** (`PDF`, `TXT`, `MD`, `CSV`) with UUID storage names, SHA-256 deduplication, and strict upload validation.
- **Page-aware extraction & parent-child chunking** preserving exact document names, page numbers, and embedding token limits.
- **Local CPU-only embeddings** using `BAAI/bge-small-en-v1.5` (384-dim, normalized, `local_files_only=True` — no paid embedding APIs).
- **Persistent vector indexing** in ChromaDB with cosine distance, deterministic vector IDs, verification before marking documents `ready`, and compensating rollback on failure.
- **Semantic retrieval & grounded RAG context construction** with similarity thresholding (`0.55`), SQLite parent context expansion, deduplication, and prompt-injection delimiter neutralization.
- **Context-aware Gemini integration** supporting student, parent, and neutral roles, academic accuracy rules, structured citations, and selective retries for transient failures.
- **Hardened frontend** using DOMPurify sanitization, safe DOM citation rendering, link hardening, table scrolling, and delete confirmation.

---

## Architecture & Data Flow

```text
ParentLM/
├── index.html                        # Three-column UI (DOMPurify, safe citations, upload/delete)
├── .env.example                      # Environment variable template (placeholder values only)
├── .gitignore                        # Excludes .env, .venv, data/, DBs, caches, and secrets
├── README.md                         # Setup, architecture, API, testing, and troubleshooting guide
└── backend/
    ├── requirements.txt              # FastAPI, Uvicorn, Pydantic, pypdf, ChromaDB, SentenceTransformers
    ├── app/
    │   ├── main.py                   # App factory, startup recovery lifespan, CORS, security headers
    │   ├── config.py                 # Validated Settings loader using python-dotenv & SecretStr
    │   ├── db.py                     # SQLite repository (documents, parent_chunks, child_chunks)
    │   ├── dependencies.py           # Lazy FastAPI DI providers for DB, storage, ChromaDB, embedder
    │   ├── routes/
    │   │   ├── health.py             # GET /api/health, GET /api/health/ready
    │   │   ├── documents.py          # Upload, list, get, reindex, delete document endpoints
    │   │   └── chat.py               # POST /api/chat with RAG retrieval & citation attribution
    │   ├── schemas/
    │   │   ├── health.py             # Health & readiness response models
    │   │   ├── documents.py          # Document record, summary, upload/list/delete models
    │   │   ├── retrieval.py          # Retrieval, parent expansion, context & citation models
    │   │   └── chat.py               # Chat request/response/error models
    │   └── services/
    │       ├── storage_service.py    # Secure local storage, magic-byte & PDF checks, SHA-256
    │       ├── pdf_extractor.py      # Page-aware PDF, TXT, MD, CSV extraction & normalization
    │       ├── chunking_service.py   # Token-aware parent (<=1000) / child (400, overlap 80) chunking
    │       ├── document_processor.py # Extraction -> chunking -> atomic SQLite commit orchestrator
    │       ├── embedding_service.py  # Local CPU BAAI/bge-small-en-v1.5 cached embedder
    │       ├── chroma_service.py     # Persistent ChromaDB cosine collection & scoped search
    │       ├── indexing_service.py   # Idempotent vector indexing, verification, rollback, recovery
    │       ├── retrieval_service.py  # Scoped search, threshold filtering & parent expansion
    │       ├── context_builder.py    # Deduplicated, delimited, bounded RAG context builder
    │       └── gemini_service.py     # Async Gemini client (x-goog-api-key, roles, retries)
    └── tests/                        # Unit, security, local-model integration, and QA tests
```

### Document Indexing Flow

```text
Upload (multipart)
  → Validate extension, size, magic bytes, PDF structure & page count
  → Compute SHA-256 (deduplicate within owner/workspace; retry failed records)
  → Save securely under DATA_DIR/uploads/<uuid>.<ext>
  → Extract page-aware text (PDF / TXT / MD / CSV)
  → Chunk into page-scoped parents (<= 1000 tokens) and overlapping children (400 / 80, <= 512)
  → Atomically persist chunks to SQLite (DATA_DIR/parentlm.db)
  → Embed child chunks locally on CPU (BAAI/bge-small-en-v1.5, normalized)
  → Upsert idempotently into ChromaDB (DATA_DIR/chroma)
  → Remove stale vector IDs & verify expected vectors/metadata
  → Mark document status='ready', stage='completed' in SQLite
```

### Grounded RAG Chat Flow

```text
POST /api/chat
  → Validate message, history, limits, owner/workspace, optional document_ids
  → Detect user role (student / parent / neutral)
  → Embed query locally (BAAI/bge-small-en-v1.5)
  → Query ChromaDB top candidate_k (12) scoped to owner/workspace (& document_ids)
  → Filter matches >= RAG_MIN_SIMILARITY (0.55) and take top_k (6)
  → Expand to unique verified SQLite parent chunks (blocking cross-doc/cross-page mismatches)
  → Build bounded, prompt-injection-delimited context (<= RAG_MAX_CONTEXT_CHARS)
  → Call Gemini REST API via x-goog-api-key header with selective retries
  → Return reply + structured citations strictly matching passages supplied to Gemini
```

---

## Technology Stack

- **Backend:** FastAPI, Uvicorn, Pydantic v2, httpx, python-dotenv, python-multipart
- **Metadata Database:** SQLite (WAL mode, foreign-key cascade deletes)
- **Vector Database:** Persistent ChromaDB (`cosine` distance, telemetry disabled)
- **Embeddings:** `sentence-transformers` + CPU-only PyTorch (`BAAI/bge-small-en-v1.5`, 384-dim)
- **Document Parsing:** `pypdf` (PDF), stdlib `csv` / UTF-8 text (CSV, TXT, MD)
- **LLM Provider:** Google Gemini REST API (`gemini-2.5-flash` by default)
- **Frontend:** Single-file HTML (`index.html`), Tailwind CSS, Marked.js, DOMPurify, FontAwesome, PDF.js
- **Testing:** `pytest` (mocked Gemini transport + real local embedding model and temp ChromaDB tests)

---

## Prerequisites

- **Windows 10/11** (commands below use PowerShell)
- **Python 3.11+** (verified on Python **3.14.5**)
- **Google Gemini API key** (free-tier compatible from https://aistudio.google.com/apikey)
- Modern web browser with internet access (for frontend CDN assets)

---

## Windows Installation

### 1. Clone and enter the project directory

```powershell
cd C:\Users\PC\Documents\Projects\ParentLM
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation in your session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies (CPU-only PyTorch recommended)

Install CPU-only PyTorch first to avoid large CUDA downloads:

```powershell
python -m pip install --only-binary=:all: torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend\requirements.txt
```

### 4. Pre-cache the local embedding model (`BAAI/bge-small-en-v1.5`)

ParentLM loads `BAAI/bge-small-en-v1.5` with `local_files_only=True` so documents are never sent to external embedding services. Run this once with internet access to populate your local Hugging Face cache:

```powershell
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"
```

### 5. Configure environment variables

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set your Gemini API key:

```env
GEMINI_API_KEY=your_real_key_from_google_ai_studio
```

> **Never commit `.env`** or expose real API keys in logs, screenshots, or Git commits.

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Gemini API key (loaded via `SecretStr`, sent in `x-goog-api-key` header) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `GEMINI_API_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta` | Gemini API base URL |
| `GEMINI_SYSTEM_PROMPT` | *(optional)* | Custom base system prompt (security & context rules remain enforced) |
| `GEMINI_TIMEOUT_SECONDS` | `30` | HTTP timeout for Gemini requests |
| `GEMINI_MAX_RETRIES` | `3` | Retry attempts for transient errors (`429`, `500`, `502`, `503`, `504`) |
| `GEMINI_RETRY_BASE_DELAY` / `GEMINI_RETRY_MAX_DELAY` | `1.0` / `16.0` | Exponential backoff bounds (seconds) |
| `RAG_ENABLED` | `true` | Enable/disable RAG retrieval in `/api/chat` |
| `DATA_DIR` | `data` | Root directory for runtime uploads, SQLite DB, and ChromaDB (gitignored) |
| `MAX_UPLOAD_FILE_BYTES` | `20971520` (20 MB) | Max uploaded file size per file |
| `MAX_PDF_PAGES` | `300` | Max page count allowed per PDF |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Locally cached SentenceTransformers model |
| `EMBEDDING_BATCH_SIZE` | `32` | Batch size for local CPU embedding generation |
| `RAG_EMBEDDING_MAX_TOKENS` | `512` | Hard token limit per embedded child chunk |
| `CHUNK_SIZE_CHILD_TOKENS` | `400` | Target child chunk size (tokens) |
| `CHUNK_OVERLAP_CHILD_TOKENS` | `80` | Overlap between consecutive child chunks (tokens) |
| `CHUNK_SIZE_PARENT_TOKENS` | `1000` | Maximum parent context chunk size (tokens) |
| `CHROMA_COLLECTION_NAME` | `parentlm_chunks` | Persistent ChromaDB collection name |
| `RAG_TOP_K` | `6` | Max relevant child chunks expanded per query |
| `RAG_CANDIDATE_K` | `12` | Candidate pool retrieved from ChromaDB before filtering |
| `RAG_MIN_SIMILARITY` | `0.55` | Minimum cosine similarity required to include a passage |
| `RAG_MAX_CONTEXT_CHARS` | `12000` | Hard character budget for grounded context sent to Gemini |
| `MAX_DOCUMENTS` / `MAX_DOCUMENT_CHARS` / `MAX_TOTAL_DOCUMENT_CHARS` | `20` / `200000` / `400000` | Request limits for legacy inline document payloads |
| `MAX_MESSAGE_CHARS` / `MAX_HISTORY_MESSAGES` | `4000` / `40` | Chat request message and history limits |
| `CORS_ORIGINS` | `http://127.0.0.1:5500,...` | Comma-separated explicit origins (`*` wildcard is rejected) |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |

---

## Running ParentLM 2.0 Locally

### 1. Start the FastAPI backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

On startup, if `DATA_DIR/parentlm.db` already exists, ParentLM automatically runs recovery for any documents left in `pending` or `processing` state by an interrupted run and cleans up partial vectors.

### 2. Open the frontend

**Option A (Recommended):** Same-origin via FastAPI — open **http://127.0.0.1:8000/** in your browser.

**Option B (Standalone static server):**

```powershell
python -m http.server 5500 --bind 127.0.0.1
```

Then open **http://127.0.0.1:5500/**. The UI automatically targets `http://127.0.0.1:8000`.

### Interactive API Docs

- Swagger UI: http://127.0.0.1:8000/api/docs
- OpenAPI JSON: http://127.0.0.1:8000/api/openapi.json

---

## API Endpoint Reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service liveness, version (`2.0.0`), model, and `gemini_configured` status |
| `GET` | `/api/health/ready` | Readiness check (`200` if API key configured, `503` otherwise) |
| `POST` | `/api/documents` | Multipart upload (`file`, optional `owner_id`, `workspace_id`); validates, deduplicates via SHA-256, extracts, chunks, embeds, indexes, and verifies before returning `ready` |
| `GET` | `/api/documents` | List documents scoped to `owner_id` & `workspace_id` (optional `status` filter) |
| `GET` | `/api/documents/{document_id}` | Get metadata and indexing status for a single document (never exposes internal paths) |
| `POST` | `/api/documents/{document_id}/reindex` | Re-process and cleanly rebuild ChromaDB vectors for an existing document |
| `DELETE` | `/api/documents/{document_id}` | Delete ChromaDB vectors, SQLite metadata/chunks, and stored file |
| `POST` | `/api/chat` | Grounded Q&A using retrieved RAG context (and backward-compatible inline `documents`); returns `reply`, `model`, `attempts`, `citations`, `rag_used`, `has_sufficient_evidence` |

---

## Running Tests

All automated tests mock Gemini API calls using `httpx.MockTransport` (no API key or paid calls required). Integration and evaluation tests exercise the real locally cached `BAAI/bge-small-en-v1.5` model and temporary persistent ChromaDB directories.

```powershell
.\.venv\Scripts\python.exe -m pytest -v backend/tests
```

---

## Security Highlights

- **Server-side secret handling:** API keys stored via Pydantic `SecretStr`, sent strictly in `x-goog-api-key` header, and redacted in logs by `_SecretRedactingFilter`.
- **Upload & path security:** Extension allowlist (`.pdf`, `.txt`, `.md`, `.csv`), PDF magic-byte & structure checks, encrypted/empty PDF rejection, streaming byte limits, sanitized display names, UUID storage filenames, and strict containment checks inside `DATA_DIR/uploads`.
- **Identifier & scope isolation:** Canonical UUID4 `document_id` validation and regex-validated `owner_id`/`workspace_id` scoping enforced in both SQLite queries and ChromaDB `$and` filters.
- **Prompt-injection defense:** Retrieved context and legacy documents are framed as untrusted data with neutralized delimiter markers (`<<<`/`>>>` → `‹‹‹`/`›››`).
- **Frontend XSS defense:** Markdown rendered via Marked.js + **DOMPurify** (`ALLOW_DATA_ATTR: false`, forbidden dangerous tags/attributes, `target="_blank" rel="noopener noreferrer"`), failing closed to plain text if DOMPurify is unavailable. Citations and filenames use safe DOM APIs (`textContent` / `createTextNode`).
- **Security headers & strict CORS:** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and explicit CORS origins (wildcard `*` rejected).

---

## Troubleshooting

- **`GEMINI_API_KEY` missing / HTTP 503 on `/api/chat`**: Ensure `.env` exists at the repository root with a valid `GEMINI_API_KEY` (not a placeholder), then restart the backend.
- **Embedding model / tokenizer unavailable (HTTP 503)**: Run the one-time pre-cache command in Step 4 above so `BAAI/bge-small-en-v1.5` exists in the local Hugging Face cache.
- **Scanned or image-only PDF rejected (HTTP 422 `no_extractable_text`)**: ParentLM extracts embedded text via `pypdf` and does not include OCR. Use a text-based PDF or export text as `.txt`/`.md`.
- **Rate limits (`429`)**: Free-tier Gemini keys enforce rate limits; ParentLM retries transient `429` responses up to `GEMINI_MAX_RETRIES` honoring `Retry-After`.
- **Upstream warning in `pytest`**: You may see a single `DeprecationWarning` from `chromadb/telemetry/opentelemetry/__init__.py` regarding `asyncio.iscoroutinefunction` on Python 3.14; this is an upstream dependency warning and does not affect functionality.

---

## Known Limitations

- **No OCR:** Scanned/image-only PDFs without embedded text cannot be indexed.
- **No user authentication:** `owner_id` and `workspace_id` provide scoped isolation at the API and storage layer, ready for future auth integration, without built-in login/password accounts.
- **Chat history is session-local:** Uploaded documents persist across server restarts in SQLite + ChromaDB, while conversation history lives in browser memory for the current session.
- **CDN assets in frontend:** Styling, Marked.js, DOMPurify, FontAwesome, and PDF.js canvas rendering require CDN access (Markdown rendering safely falls back to plain text if DOMPurify cannot load).
- **Similarity threshold:** `RAG_MIN_SIMILARITY=0.55` is calibrated for `BAAI/bge-small-en-v1.5` on academic evaluation queries; tune in `.env` if your corpus uses very different phrasing.
