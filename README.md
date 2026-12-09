# IntelliDoc AI

IntelliDoc AI is a learning-focused document research assistant. It extracts text from uploaded PDFs, indexes overlapping passages with local sentence embeddings, retrieves relevant passages from ChromaDB, and asks Gemini to answer from those passages with verified filename and page citations.

## What it does

- Uploads and validates PDFs, extracts page-level text, detects duplicate files, and stores the original PDF locally.
- Splits each page into token-aware overlapping chunks and embeds them with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- Stores chunk text, embeddings, and citation metadata in persistent ChromaDB using cosine distance.
- Retrieves the top-k passages, optionally filtered to one document, and sends them to Gemini with instructions to treat retrieved text as untrusted evidence and abstain when it is insufficient.
- Checks model citation labels against retrieved passages before returning source filenames and page numbers.
- Provides a Streamlit interface for uploads, library management, and cited research chat.

## Architecture and data flow

```mermaid
flowchart LR
    U[PDF upload in Streamlit] --> API[FastAPI upload route]
    API --> V[PDF validation and page extraction]
    V --> C[Token-aware page chunking]
    C --> E[Local Sentence Transformers embeddings]
    E --> DB[(Persistent ChromaDB)]
    Q[Question in Streamlit] --> QA[FastAPI chat route]
    QA --> QE[Question embedding]
    QE --> R[Top-k semantic retrieval]
    R --> DB
    R --> P[Context with temporary source labels]
    P --> G[Gemini]
    G --> CV[Validate labels and resolve citations]
    CV --> A[Grounded answer or abstention]
    A --> U
```

See [docs/architecture.md](docs/architecture.md) for component boundaries, persistence, errors, and deployment notes; [docs/learning_notes.md](docs/learning_notes.md) for the AI concepts behind the implementation.

For benchmark definitions and metric limits, read [docs/evaluation_methodology.md](docs/evaluation_methodology.md). The [interview guide](docs/interview_questions.md) has 34 questions with implementation-focused answers.

## Requirements

- Python 3.12
- Internet access on first install and first embedding-model download
- A Gemini API key for generated answers (PDF processing and retrieval evaluation do not need it)
- Optional: Docker Desktop with Docker Compose for containerized execution

## Run locally

From the project root, create and activate a virtual environment, then install dependencies:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY` for chat. Never commit `.env`; `.env.example` is safe to share.

Start the API in the first terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload
```

Start the UI in a second terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py
```

Open the Streamlit URL printed in the terminal (normally `http://localhost:8501`). FastAPI's interactive API docs are at `http://127.0.0.1:8000/docs`. The frontend API address defaults to `http://127.0.0.1:8000`; set `INTELLIDOC_API_URL` to override it.

The first API startup downloads the embedding model into `data/model_cache`. The original PDFs and JSON catalog are stored in `data/uploads`; Chroma vectors persist in `data/chroma_db`. These local data directories are excluded from Git.

## Run with Docker Compose

Copy `.env.example` to `.env`, add the Gemini key if chat is needed, then run:

```powershell
docker compose up --build
```

Open `http://localhost:8501` for Streamlit and `http://localhost:8000/docs` for the API. Docker Compose keeps uploads, vectors, and the model cache in named volumes so they survive container recreation. Stop the services with `docker compose down`; this preserves the named volumes. To remove those volumes and all stored documents/index data, use `docker compose down --volumes`.

The first container start may take several minutes while the local embedding model downloads. The API health check begins after this initialization. See [Dockerfile](Dockerfile) and [compose.yaml](compose.yaml).

## Tests and evaluation

Run the complete automated suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run the synthetic retrieval benchmark without Gemini:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rag
```

To also call Gemini and score response keyword coverage, citation correctness, and abstention, configure `GEMINI_API_KEY` in `.env` and run:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_rag --with-llm
```

The 10-case dataset is at [docs/evaluation_dataset.json](docs/evaluation_dataset.json). Metrics and limitations are described in [docs/evaluation_methodology.md](docs/evaluation_methodology.md). Generated JSON reports are local artifacts and are ignored by Git.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | empty | Secret key for answer generation |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model identifier |
| `UPLOAD_DIR` | `data/uploads` | Original PDFs and document metadata |
| `CHROMA_DIR` | `data/chroma_db` | Persistent vector database directory |
| `MAX_UPLOAD_MB` | `20` | Maximum PDF upload size |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `MODEL_CACHE_DIR` | `data/model_cache` | Downloaded model cache |
| `CHUNK_SIZE_TOKENS` | `250` | Target size within MiniLM's input limit |
| `CHUNK_OVERLAP_TOKENS` | `50` | Repeated tokens between adjacent chunks |
| `RETRIEVAL_TOP_K` | `5` | Maximum passages retrieved per question |
| `INTELLIDOC_API_URL` | `http://127.0.0.1:8000` | FastAPI base URL used by Streamlit |

## Repository map

```text
backend/app/       FastAPI routes, settings, schemas, and RAG services
backend/tests/     Unit and API tests
frontend/          Streamlit UI and its HTTP client
scripts/           Local benchmark runner
docs/              Architecture, API, learning notes, and evaluation guide
data/              Local uploads, Chroma files, and embedding cache (ignored)
Dockerfile         Shared image for API and Streamlit processes
compose.yaml       Two-service local deployment with persistent volumes
```

## Scope and limitations

This is a single-user educational MVP. It has no authentication, authorization, OCR for image-only PDFs, relational catalog, or multi-user isolation. Prompt instructions and citation-label validation reduce unsupported answers but cannot prove that every claim is entailed by its cited passage. Gemini receives retrieved document excerpts for inference. See the evaluation methodology before interpreting benchmark scores.
