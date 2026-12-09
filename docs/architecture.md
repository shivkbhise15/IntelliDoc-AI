# System architecture

## Components

```mermaid
flowchart TB
    Browser[User browser]
    UI[Streamlit frontend]
    API[FastAPI application]
    DOC[DocumentService]
    CHUNK[ChunkingService]
    EMB[EmbeddingService]
    VDB[(ChromaDB persistent collection)]
    FILES[(PDF files and JSON catalog)]
    RAG[RAGService]
    LLM[LLMService / Google Gen AI SDK]
    GEM[Gemini API]
    Browser --> UI
    UI -->|HTTP and multipart| API
    API --> DOC
    DOC -->|pages and metadata| FILES
    DOC --> CHUNK
    CHUNK --> EMB
    EMB --> VDB
    API --> RAG
    RAG --> EMB
    RAG --> VDB
    RAG --> LLM
    LLM --> GEM
    RAG -->|validated citation sources| API
    API --> UI
```

The frontend and backend run as separate processes. Streamlit contains presentation logic and an HTTP client; it does not import backend services. FastAPI translates HTTP payloads into service calls. Services isolate PDF handling, tokenization, vector persistence, and model-provider behavior so they can be tested without a browser.

## Upload and indexing flow

1. Streamlit sends a PDF as multipart field `file` to `POST /api/v1/documents/upload`.
2. FastAPI enforces the configured byte limit and `DocumentService` checks the extension, PDF signature, encryption state, and parseability.
3. The extractor reads each page and preserves its one-based page number. A SHA-256 digest identifies exact duplicate content.
4. The original bytes and a JSON document record are written under a generated UUID, avoiding unsafe user-controlled storage paths.
5. `ChunkingService` tokenizes each page with the embedding model tokenizer. It uses a 250-token target and 50-token overlap. A page remains the citation boundary.
6. `EmbeddingService` encodes each chunk into a normalized 384-dimensional vector. The embedding model is local and cached under `data/model_cache`.
7. `VectorStoreService` stores vector, text, and metadata (`document_id`, source filename, page, chunk index, token count) in a persistent cosine-distance Chroma collection.

If an exact duplicate is uploaded, the existing record is returned and chunks are not indexed twice. Empty extraction can still produce a stored document with a warning and no searchable passages.

## Question and answer flow

1. Streamlit sends a question and optional `document_id` to `POST /api/v1/chat/ask`.
2. The same local embedding model encodes the question, keeping query and passage vectors in one space.
3. Chroma returns nearest chunks up to `RETRIEVAL_TOP_K`, optionally constrained by a document metadata filter. The service retains cosine distance and similarity for debugging and evaluation.
4. `RAGService` labels each passage `[S1]`, `[S2]`, and so on and includes its filename and page in the context.
5. `LLMService` sends question and retrieved context to Gemini via the official Google Gen AI SDK. The system instruction says retrieved text is untrusted, forbids following embedded instructions, requires evidence-based answers, and requires provided source labels.
6. `RAGService` accepts only labels belonging to the retrieved set. It maps accepted labels back to document/page metadata. If retrieval is empty, the model abstains, or no valid citation is returned, the application returns an explicit abstention response rather than invented references.
7. Streamlit renders the answer and source cards with filename and page number.

The application validates citation identity, not semantic entailment. It cannot guarantee that each statement is supported merely because a valid page label appears.

## Storage and data boundaries

- `data/uploads`: original PDFs and their JSON catalog records.
- `data/chroma_db`: local persistent Chroma index.
- `data/model_cache`: downloaded Sentence Transformers model.
- Docker Compose maps these to persistent named volumes.
- `.env` holds local secrets and is ignored by Git. `.env.example` contains safe defaults only.
- Evaluation uses an isolated temporary Chroma directory and a synthetic benchmark corpus.

Chroma is used for semantic chunk retrieval, not transactional document catalog operations. The small MVP catalog is JSON. A relational database could replace the JSON catalog if concurrent users or richer queries become necessary.

## API boundary and errors

Routes are versioned under `/api/v1`. Pydantic models validate requests and response shapes. Upload returns `201`, exact duplicates return `200`; invalid PDFs return `400`, oversize uploads `413`, invalid request bodies `422`, missing Gemini configuration `503`, provider failures `502`, and unknown documents `404`. A central exception handler logs unexpected server failures and returns a generic `500` detail without exposing stack traces.

The health route reports local API state, embedding model, and indexed chunk count. It does not call Gemini. The API lazily creates the Gemini client when the first chat request arrives, so document upload and retrieval health do not require the API key.

## Evaluation and deployment

The synthetic QA dataset and runner are documented in [evaluation_methodology.md](evaluation_methodology.md). Retrieval can be measured without Gemini; response support, citation correctness, and abstention require `--with-llm` and a configured Gemini key. These metrics are diagnostic signals, not proof of production quality.

For local deployment, Compose runs one API container and one Streamlit container from the same image. The API initializes the local embedding model, persists state in named volumes, and exposes the health endpoint. The UI reaches the API through the Compose service name `api`. This setup is for a trusted local environment; it does not add authentication or production ingress controls.
