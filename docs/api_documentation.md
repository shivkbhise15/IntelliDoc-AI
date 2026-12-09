# API documentation

The local FastAPI server exposes the versioned endpoints below. Interactive request documentation is available at `http://127.0.0.1:8000/docs` while the server is running.

## Run the server

From the project root, install the project requirements and start Uvicorn:

```powershell
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload
```

The project `.env` file must contain `GEMINI_API_KEY` before chat requests can call Gemini. PDF ingestion and health checks do not require that key.

## `POST /api/v1/documents/upload`

Accepts a multipart form field named `file` containing a PDF. The API validates the upload, extracts page text, chunks and embeds it, then stores the chunks in persistent ChromaDB.

**Success:** `201 Created`; an identical PDF already in the catalog returns `200 OK` with `duplicate: true`.

```json
{
  "document": {
    "document_id": "7dbbb71f-c31d-45b3-bb54-79f77e0d2d73",
    "original_filename": "report.pdf",
    "page_count": 8,
    "uploaded_at": "2026-12-04T12:00:00+00:00"
  },
  "chunks_indexed": 12,
  "duplicate": false,
  "warning": null
}
```

Errors: `400` invalid or unreadable PDF; `413` exceeds `MAX_UPLOAD_MB`; `500` indexing failed.

The upload is read with a `MAX_UPLOAD_MB + 1` byte cap so a large body is rejected without loading the entire file into memory. An empty-text PDF may be retained with `warning` set and `chunks_indexed` equal to zero; image-only OCR is not implemented.

## `GET /api/v1/documents`

Returns the locally stored document catalog, newest upload first.

**Success:** `200 OK`, with `documents` and `total`.

Each document summary includes its UUID `document_id`, original filename, page count, and UTC upload timestamp. The stored disk filename is not exposed.

## `DELETE /api/v1/documents/{document_id}`

Removes the PDF and its metadata, plus the document's ChromaDB chunks.

**Success:** `200 OK` with `document_id` and `deleted_chunks`. Unknown IDs return `404 Not Found`.

Deletion removes the associated Chroma chunks, PDF bytes, and JSON catalog record.

## `POST /api/v1/chat/ask`

Accepts JSON with a required question and optional document filter:

```json
{
  "question": "What were the key findings?",
  "document_id": "7dbbb71f-c31d-45b3-bb54-79f77e0d2d73"
}
```

**Success:** `200 OK`, with a grounded answer, validated `sources`, `retrieved_count`, and `abstained` flag. Each source contains its temporary source label, document ID, original filename, and page number.

Example response:

```json
{
  "answer": "The report identifies two main findings [S1].",
  "sources": [
    {
      "source_id": "S1",
      "document_id": "7dbbb71f-c31d-45b3-bb54-79f77e0d2d73",
      "filename": "report.pdf",
      "page_number": 4
    }
  ],
  "retrieved_count": 5,
  "abstained": false
}
```

When no usable evidence or valid citation is available, the response contains the configured abstention text, an empty `sources` array, and `abstained: true`. The app validates citation labels against retrieved passages; semantic entailment is not automatically proven.

Invalid input returns `422 Unprocessable Entity`; missing Gemini configuration returns `503 Service Unavailable`; provider failures return `502 Bad Gateway`.

## `GET /api/v1/health`

Returns `200 OK` with API status, embedding model name, and current indexed chunk count. It checks the local app and vector store but does not make a Gemini network request.

Example:

```json
{"status": "ok", "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "indexed_chunks": 12}
```

The embedding model is initialized at API startup, so health becomes available after startup initialization completes. The Gemini client is created only when the first chat request needs it.

## Error response shape

FastAPI validation and application errors return JSON with a `detail` field. Unexpected server exceptions are logged with the request method and path, while clients receive a generic `500` message rather than a traceback. The API does not include authentication; run it only in a trusted local environment.
