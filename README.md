# ParentLM 2.0
### Local Document Intelligence & Retrieval-Augmented Generation (RAG)

ParentLM 2.0 is a full-stack document intelligence application that enables users to interact with their documents through AI-powered question answering. It combines hierarchical document chunking, locally generated embeddings, persistent vector storage, semantic retrieval, and context-grounded responses with source citations.

The system is designed to retrieve relevant information from uploaded documents and provide answers grounded in the available content.

## Key Features

- **Multi-format document ingestion:** Supports PDF, TXT, Markdown, and CSV files.
- **Hierarchical chunking:** Implements parent-child chunking to balance precise retrieval with broader contextual understanding.
- **Local embeddings:** Uses the `BAAI/bge-small-en-v1.5` Sentence Transformer model to generate 384-dimensional embeddings.
- **Persistent vector database:** Stores and retrieves document embeddings using ChromaDB.
- **Semantic search:** Uses cosine similarity-based retrieval with configurable relevance filtering.
- **Context-aware generation:** Expands retrieved child chunks into their corresponding parent context before constructing the RAG prompt.
- **Source citations:** Provides document and page-level citation metadata with generated responses.
- **Document management:** Supports uploading, listing, inspecting, reindexing, and deleting documents.
- **Persistent metadata:** Uses SQLite for document and chunk metadata storage.
- **Duplicate detection:** Uses SHA-256 hashing to identify duplicate documents.
- **Recovery mechanisms:** Includes indexing recovery and consistency handling for interrupted operations.
- **Security-conscious ingestion:** Implements filename sanitization, upload validation, path containment, and file-size limits.

## Architecture

```mermaid
flowchart TD
    A["User uploads document"] --> B["FastAPI Upload API"]
    B --> C["Secure Local File Storage"]
    C --> D["PDF / TXT / MD / CSV Extraction"]
    D --> E["Parent-Child Chunking"]
    E --> F[("SQLite Persistence")]
    E --> G["Local BGE Embedding Model"]
    G --> H[("Persistent ChromaDB")]

    I["User Question"] --> J["FastAPI Chat API"]
    J --> K["Query Embedding"]
    K --> L["Cosine Similarity Search"]
    H --> L
    L --> M["Relevance Filtering"]
    M --> N["Parent Context Expansion"]
    F --> N
    N --> O["RAG Context Builder"]
    O --> P["Gemini API"]
    P --> Q["Grounded Answer + Citations"]
```

## How It Works

### 1. Document Ingestion
Users upload supported documents through the application. The backend validates the files, stores them securely, and extracts their contents.

### 2. Parent-Child Chunking
Extracted text is divided into hierarchical chunks:

| Parameter | Configuration |
|---|---:|
| Parent chunk size | 1000 tokens |
| Child chunk size | 400 tokens |
| Chunk overlap | 80 tokens |
| Embedding model token limit | 512 tokens |

The implementation uses the model's tokenizer for token-aware chunking and validates the token limit, including special tokens.

### 3. Embedding Generation
The local `BAAI/bge-small-en-v1.5` model generates normalized, 384-dimensional embeddings. This avoids depending on a paid external embedding API.

### 4. Persistent Storage
The application uses two complementary storage systems:

- **SQLite:** Stores structured document and chunk metadata, relationships, and processing states.
- **ChromaDB:** Stores vector embeddings and supports similarity-based retrieval.

### 5. Semantic Retrieval
When a user asks a question, the application generates a query embedding and searches the vector database using cosine similarity.

Retrieved results are filtered using a relevance threshold. The corresponding parent chunks are then expanded to provide more complete context.

### 6. Context-Grounded Answer Generation
The context builder prepares relevant document passages and citation metadata. The resulting context is passed to Google's Gemini API to generate an answer grounded in the retrieved document content.

The application also handles insufficient evidence rather than treating every retrieved result as reliable information.

## Technology Stack

| Layer | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Frontend | HTML, CSS, JavaScript |
| LLM | Google Gemini API |
| Embeddings | Sentence Transformers |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Vector Database | ChromaDB |
| Metadata Database | SQLite |
| Document Processing | PDF, TXT, Markdown, CSV extraction |
| Testing | Pytest |
| API Documentation | FastAPI / OpenAPI |

## Project Structure

```text
ParentLM/
├── backend/
│   └── app/
│       ├── main.py
│       ├── config.py
│       └── ...
├── tests/
├── index.html
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt
```

*The structure above highlights the main project components; individual service and test modules are organized within their respective directories.*

## Getting Started

### Prerequisites

- Python installed
- Git
- A Google Gemini API key
- Internet connectivity for initial dependency/model setup, if required

### 1. Clone the repository

```bash
git clone https://github.com/husna04-hub/ParentLM.git
cd ParentLM
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file using `.env.example` as the template.

Add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Configure any additional settings using the variables documented in `.env.example`.

**Important:** Never commit `.env` files, API keys, credentials, or private documents to GitHub.

### 5. Start the application

```bash
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Open the application:

```text
http://127.0.0.1:8000/
```

Interactive API documentation:

```text
http://127.0.0.1:8000/api/docs
```

## API Capabilities

The backend exposes document management and conversational endpoints.

| Capability | Description |
|---|---|
| Upload | Upload and process supported documents |
| List | Retrieve available documents |
| Details | Inspect document metadata and status |
| Reindex | Rebuild document indexing |
| Delete | Remove a document |
| Chat | Ask questions with optional RAG retrieval |

The chat API supports document-aware question answering, retrieval configuration, and citation-bearing responses.

Refer to `/api/docs` for the available routes, request schemas, and response formats.

## Testing & Quality Assurance

ParentLM 2.0 includes unit, integration, persistence, retrieval, and release-readiness tests.

**Final test result: 151 passed**

The test suite covers:

- Configuration and application initialization
- Document validation and extraction
- Parent-child chunking and tokenizer limits
- SQLite persistence and document lifecycle operations
- Local embedding generation
- ChromaDB indexing and persistence
- Semantic retrieval and context construction
- Retrieval evaluation and relevance filtering
- Indexing recovery
- API and frontend integration
- Security-related validation and release-readiness checks

### Retrieval Evaluation

A small 10-query evaluation was conducted:

| Evaluation | Result |
|---|---:|
| Relevant queries with correct document and page retrieval | 6/6 |
| Irrelevant queries rejected by relevance filtering | 4/4 |
| Configured similarity threshold | 0.55 |

These results demonstrate the retrieval behavior on the evaluation dataset and should not be interpreted as a large-scale production benchmark.

## Security & Reliability

The project incorporates several security and reliability measures:

- Sanitized filenames and controlled local file storage.
- Path-containment checks to prevent unsafe file access.
- Upload size and document validation.
- SHA-256 duplicate detection.
- Owner/workspace scoping in document operations and retrieval.
- Prompt construction that treats uploaded document content as untrusted input.
- Safe frontend rendering and DOM sanitization.
- Recovery handling for interrupted indexing operations.
- Environment-based API key configuration.

## Current Limitations

- Scanned PDFs requiring OCR are not currently supported.
- Built-in user authentication is not implemented.
- Chat history is browser-session-local.
- The retrieval evaluation dataset is relatively small.
- Similarity thresholds may require tuning for different document collections.
- Some frontend dependencies rely on external CDNs.

## Future Improvements

Potential areas for further development include:

- OCR support for scanned documents.
- User authentication and role-based access control.
- Persistent conversation history.
- Expanded multilingual document retrieval evaluation.
- Advanced retrieval strategies and reranking.
- Larger-scale performance and retrieval benchmarking.
- Improved deployment and monitoring support.

## Author

**Syeda Husna Fathima**

B.Tech – Electronics and Communication Engineering  

GitHub: [husna04-hub](https://github.com/husna04-hub)

Project Repository: [ParentLM](https://github.com/husna04-hub/ParentLM)

---

*ParentLM 2.0 — Turning documents into searchable, contextual knowledge.*
