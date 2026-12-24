# ParentLM

ParentLM is an AI-powered educational companion for parents that helps them understand, monitor, and improve their child's academic journey using uploaded documents (report cards, exam schedules, syllabi) and Gemini-powered Q&A.

Phase 0 (**Security and Backend Foundation**) preserves the original three-column ParentLM interface while moving Gemini API communication to a modular FastAPI backend with strict secret handling, input validation, selective retries, and DOMPurify-sanitised Markdown rendering.

## Project Architecture

```text
ParentLM/
├── index.html                    # Existing three-column UI (hardened with DOMPurify & backend API calls)
├── .env.example                  # Environment variable template (placeholder values only)
├── .gitignore                    # Excludes .env, .venv, caches, logs, and secret files
├── README.md                     # Setup, usage, testing, and security documentation
└── backend/
    ├── requirements.txt          # Minimal Python dependencies (FastAPI, Uvicorn, Pydantic, etc.)
    ├── app/
    │   ├── main.py               # FastAPI app factory, CORS, security headers, frontend serving
    │   ├── config.py             # Validated settings loader using python-dotenv & SecretStr
    │   ├── routes/
    │   │   ├── health.py         # GET /api/health and GET /api/health/ready
    │   │   └── chat.py           # POST /api/chat with server-side size/input validation
    │   ├── schemas/
    │   │   ├── health.py         # Pydantic response models for health endpoints
    │   │   └── chat.py           # Pydantic request/response/error models
    │   └── services/
    │       └── gemini_service.py # Async Gemini REST client with x-goog-api-key & selective retries
    └── tests/
        ├── conftest.py           # Shared test fixtures and mocked httpx transport
        ├── test_health.py        # Health, readiness, CORS, security header, and index tests
        ├── test_config.py        # Config validation and secret-redaction tests
        ├── test_chat.py          # Chat validation, size limits, and error-mapping tests
        └── test_gemini_service.py # Retry, backoff, timeout, and malformed-response tests
```

### Request Flow

1. The browser loads `index.html` and performs `GET /api/health` to check whether the backend is reachable and whether `GEMINI_API_KEY` is configured.
2. PDF/TXT/MD/CSV files are parsed and rendered visually in the browser (PDF.js canvas rendering is preserved).
3. Questions, conversation history, and extracted document text are sent to `POST /api/chat`.
4. FastAPI validates payload structure and limits, attaches the `x-goog-api-key` header server-side, and calls Gemini (`gemini-2.5-flash` by default).
5. Transient errors (`429`, `500`, `502`, `503`, `504`, timeouts, connection failures) are retried with exponential backoff and jitter up to `GEMINI_MAX_RETRIES`. Permanent errors (`400`, `401`, `403`, `404`, `422`, missing key, malformed responses) fail immediately.
6. The frontend renders Markdown replies through `marked.parse(...)` **sanitised by DOMPurify** (falling back to plain text if DOMPurify fails to load).

## Prerequisites

- **Windows 11** (commands below use PowerShell)
- **Python 3.11+** (verified on Python 3.14.5)
- **Google Gemini API key** (compatible with the Gemini API free tier, subject to Google's rate limits and quotas)
- Modern web browser with internet access (for Tailwind, Marked.js, DOMPurify, FontAwesome, and PDF.js CDNs)

## Windows 11 Setup

### 1. Open PowerShell in the project folder

```powershell
cd C:\Users\PC\Documents\Projects\ParentLM
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks script activation, run this once for the current session:
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .\.venv\Scripts\Activate.ps1
> ```

### 3. Install dependencies

```powershell
python -m pip install -r backend\requirements.txt
```

### 4. Configure environment variables

Copy the template file and edit `.env` locally:

```powershell
Copy-Item .env.example .env
```

Open `.env` and set your real Gemini API key:

```env
GEMINI_API_KEY=your_real_key_from_google_ai_studio
```

You can obtain a free-tier key from Google AI Studio: https://aistudio.google.com/apikey

Optional configuration keys in `.env` (defaults shown in `.env.example`):

- `GEMINI_MODEL` (default: `gemini-2.5-flash`)
- `GEMINI_TIMEOUT_SECONDS` (default: `30`)
- `GEMINI_MAX_RETRIES` (default: `3`)
- `GEMINI_RETRY_BASE_DELAY` / `GEMINI_RETRY_MAX_DELAY` (default: `1.0` / `16.0` seconds)
- `MAX_DOCUMENTS`, `MAX_DOCUMENT_CHARS`, `MAX_TOTAL_DOCUMENT_CHARS`, `MAX_MESSAGE_CHARS`, `MAX_HISTORY_MESSAGES`
- `CORS_ORIGINS` (comma-separated explicit origins; `*` wildcard is rejected)
- `LOG_LEVEL` (default: `INFO`)

> **Never commit `.env`** or share real API keys in chat, screenshots, or Git commits.

## Starting the Backend

With `.venv` activated, from the repository root:

```powershell
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Or without activating the environment:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Useful endpoints:

- Frontend UI (served directly by FastAPI): http://127.0.0.1:8000/
- Health check: http://127.0.0.1:8000/api/health
- Readiness check: http://127.0.0.1:8000/api/health/ready
- Interactive API docs: http://127.0.0.1:8000/api/docs

## Starting the Frontend

### Option A (Recommended): Served directly by FastAPI

Open http://127.0.0.1:8000/ in your browser while the backend is running. Same-origin requests require no extra server or CORS setup.

### Option B: Standalone static server

In a second PowerShell window from the repository root:

```powershell
python -m http.server 5500 --bind 127.0.0.1
```

Then open http://127.0.0.1:5500/. The frontend automatically targets `http://127.0.0.1:8000` when opened from a different local port (which is allowed by the default `CORS_ORIGINS`).

## Running Tests

All tests mock Gemini API responses using `httpx.MockTransport`, so **no API key or paid API calls are required**:

```powershell
.\.venv\Scripts\python.exe -m pytest -v backend/tests
```

## Security Notes

- **Server-side API keys only**: Gemini API keys are read from environment variables / `.env` using Pydantic `SecretStr` and sent via the `x-goog-api-key` HTTP header (never in query strings, browser code, API responses, or logs).
- **Log redaction**: A logging filter redacts configured API key values as a defense-in-depth measure if an exception message ever includes them.
- **XSS protection**: All untrusted document filenames, document contents, user messages, and error messages are inserted using DOM APIs (`textContent` / `setAttribute`) instead of raw `innerHTML`. AI Markdown responses are sanitised with **DOMPurify** with forbidden dangerous tags/attributes and safe link attributes (`target="_blank" rel="noopener noreferrer"`). If DOMPurify is unavailable, rendering fails closed to plain text.
- **Prompt-injection framing**: Uploaded document contents are wrapped in explicit delimiters and marked as untrusted reference data in the system instruction.
- **Strict validation**: Both the frontend and backend validate file/message/history/document limits; the backend authoritatively enforces them with Pydantic (`extra="forbid"`) and configured size caps.
- **Explicit CORS & security headers**: Wildcard `*` CORS origins are rejected. Responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- **No concurrent chat corruption**: The frontend blocks overlapping requests, snapshots history per request, ignores stale responses if chat is cleared mid-flight, and aborts in-flight requests cleanly on reset.

## Known Limitations (Phase 0)

- Document storage and chat history remain in browser memory for Phase 0 (refreshing the page clears uploaded documents and chat history).
- Scanned/image-only PDFs are still not OCR-processed; text extraction relies on embedded PDF text via PDF.js.
- Frontend relies on external CDNs (Tailwind CSS, Marked.js, DOMPurify, FontAwesome, PDF.js). Offline use or strict CDN blocking disables PDF rendering or styling (though Markdown rendering safely falls back to plain text without DOMPurify).
- No user authentication or database persistence is included in Phase 0 (out of scope until later approved phases).

## Phase 1 Progress

### Milestone 3 — Extraction & Parent-Child Chunking

- **Document extraction** (`backend/app/services/pdf_extractor.py`): Page-aware extraction for PDF (`pypdf`), TXT, Markdown (preserving indentation, headings, and formulas), and CSV (column-mapped rows preserving row/column relationships). Handles UTF-8 / UTF-8 BOM, Unicode including Indian languages, empty-page detection, scanned/image-only PDF rejection, corrupted/encrypted PDF handling, and structured extraction status/metadata.
- **Option A parent-child chunking** (`backend/app/services/chunking_service.py`): Page-scoped parent chunks (max `1000` tokens) and overlapping child chunks (target `400` tokens, overlap `80` tokens, strictly `<= 512` tokens including `[CLS]`/`[SEP]` special tokens) using the exact locally cached embedding model tokenizer (`BAAI/bge-small-en-v1.5`) with validation of sizes, offsets, page alignment, and parent-child references.
- **Processing pipeline & SQLite integration** (`backend/app/services/document_processor.py`, `backend/app/db.py`): Processes securely stored files, fails cleanly if the configured local tokenizer is unavailable (no silent word/character approximation), and atomically commits or rolls back parent/child chunks together with document status and counts inside one SQLite transaction.

### Milestone 4 — Local Embeddings & Persistent ChromaDB Indexing

- **Embedding service** (`backend/app/services/embedding_service.py`): Uses CPU-only `SentenceTransformer` with `local_files_only=True` and `normalize_embeddings=True` for `BAAI/bge-small-en-v1.5` (384-dim vectors, cached in-process and reused across documents). Rejects inputs exceeding `512` tokens instead of silently truncating, rejects missing local models with no fallback to random/approximate embeddings, and never sends document contents to external APIs.
- **ChromaDB service** (`backend/app/services/chroma_service.py`): Manages a single persistent collection (`CHROMA_COLLECTION_NAME`, default `parentlm_chunks`) inside `DATA_DIR/chroma` using cosine distance (`hnsw:space: cosine`). Telemetry is disabled (`anonymized_telemetry=False`). Deterministic vector IDs prevent duplicate vectors on repeated upserts, and all metadata is validated to ChromaDB primitive types.
- **Metadata stored per child vector**: `document_id`, `document_name`, `child_chunk_id`, `parent_chunk_id`, `page_number`, `child_index`, `owner_id`, `workspace_id`, `embedding_model`. Only child chunks are embedded; full parent context passages remain in SQLite.
- **Indexing & recovery flow** (`backend/app/services/indexing_service.py`):
  `SQLite document → load & validate parent/child chunks → resolve exact child text → batch embed children (EMBEDDING_BATCH_SIZE=32) → upsert to ChromaDB → remove stale vector IDs → verify vector count & metadata → mark SQLite ready/completed`.
  Because SQLite and ChromaDB do not share a distributed transaction, failures during embedding, upsert, verification, or final SQLite update trigger compensating ChromaDB rollback and record `status="failed"` in SQLite. `recover_interrupted_indexing(...)` cleans partial vectors for interrupted documents before resetting SQLite state, and `check_index_consistency(...)` detects drift between SQLite and ChromaDB.
- **Configuration**: `EMBEDDING_MODEL`, `EMBEDDING_BATCH_SIZE` (default `32`), `RAG_EMBEDDING_MAX_TOKENS` (`512`), `CHROMA_COLLECTION_NAME` (`parentlm_chunks`), `DATA_DIR` (`data`).
- **Tests**: Run all unit and local cached-model/ChromaDB integration tests with:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v backend/tests
  ```
  Semantic retrieval and RAG answer generation are deferred to Milestone 5.

### Milestone 5 — Semantic Retrieval, Relevance Filtering & RAG Context Construction

- **Retrieval schemas** (`backend/app/schemas/retrieval.py`): Pydantic models (`extra="forbid"`) for `CitationMetadata`, `RetrievedChildChunk`, `ExpandedParentContext`, `RetrievalResult`, `ContextBlock`, and `BuiltContext`.
- **ChromaDB cosine search** (`backend/app/services/chroma_service.py`): Adds `query_similar_vectors(...)` with mandatory `owner_id`/`workspace_id` `$and` filtering, optional `document_ids` filtering, empty-collection safety, and `cosine_distance_to_similarity(d) = 1 - d` (clamped to `[-1, 1]` for float precision only; never inflated).
- **Retrieval & parent expansion** (`backend/app/services/retrieval_service.py`):
  `query → LocalEmbeddingService (cached CPU BAAI/bge-small-en-v1.5, normalized, <=512 tokens) → ChromaDB top candidate_k (12) → owner/workspace & ready-status defense-in-depth check → filter sim >= rag_min_similarity (0.55) → top_k (6) → SQLite parent lookup & dedup (blocking missing/cross-doc/cross-page parents) → deterministic ranking`.
- **Context construction** (`backend/app/services/context_builder.py`): Builds cited, delimited `<<<SOURCE N START: ...>>>` / `<<<SOURCE N END>>>` blocks wrapped in an untrusted-data safety header, neutralizes embedded delimiter markers (`<<<`/`>>>` → `‹‹‹`/`›››`), deduplicates identical parent passages, enforces `RAG_MAX_CONTEXT_CHARS` (`12000`) strictly with word-safe truncation, and returns explicit empty state (`has_sufficient_evidence=False`) when no relevant passage meets threshold.
- **Evaluation & threshold calibration** (`backend/tests/test_retrieval_eval.py`): Evaluated 10 deterministic queries (6 relevant math/science/schedule + 4 irrelevant including a school-bus near-domain query) with cached `BAAI/bge-small-en-v1.5`:
  - Relevant similarity range: `0.7073–0.8736` (`6/6` exact doc+page hits)
  - Irrelevant similarity range: `0.3804–0.4948` (`4/4` rejected below `0.55`)
  - Retained `RAG_MIN_SIMILARITY=0.55` (sits cleanly inside the `[0.4948, 0.7073]` gap; re-evaluate on larger real-world PDFs later).
- **Tests**: Run all unit, integration, and retrieval evaluation tests with:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v backend/tests
  ```
  Chat API integration (`/api/chat`) and frontend changes are deferred to subsequent milestones.
