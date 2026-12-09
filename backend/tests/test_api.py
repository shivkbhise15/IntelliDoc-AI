from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.api.dependencies import AppServices
from app.core.config import Settings
from app.main import create_app
from app.services.document_service import DocumentService
from app.services.rag_service import RAGResponse, SourceCitation


class FakeChunkingService:
    def chunk_pages(self, pages, document_id):
        return []


class FakeEmbeddingService:
    model_name = "unit-test-model"
    dimension = 2

    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, question):
        return [1.0, 0.0]


class FakeVectorStore:
    def __init__(self):
        self.deleted = []
        self.collection = SimpleNamespace(count=lambda: 3)

    def add_chunks(self, chunks, embeddings, source_filename):
        return len(chunks)

    def delete_document(self, document_id):
        self.deleted.append(document_id)
        return 2


class FakeRAGService:
    def ask(self, question, document_id=None):
        return RAGResponse(
            answer="A cited answer [S1].",
            sources=[
                SourceCitation(
                    source_id="S1",
                    document_id=document_id or "doc-1",
                    filename="source.pdf",
                    page_number=2,
                    chunk_id="chunk-1",
                )
            ],
            retrieved_count=1,
            abstained=False,
        )


def make_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def build_client(tmp_path: Path, *, rag_service=None, max_upload_mb=1):
    settings = Settings(
        _env_file=None,
        gemini_api_key=None,
        upload_dir=tmp_path / "uploads",
        chroma_dir=tmp_path / "chroma",
        max_upload_mb=max_upload_mb,
    )
    vector_store = FakeVectorStore()
    services = AppServices(
        settings=settings,
        document_service=DocumentService(
            settings.upload_dir,
            max_upload_bytes=settings.max_upload_mb * 1024 * 1024,
        ),
        chunking_service=FakeChunkingService(),
        embedding_service=FakeEmbeddingService(),
        vector_store=vector_store,
        rag_service=rag_service,
    )
    client = TestClient(create_app(settings=settings, services=services))
    client.__enter__()
    return client, services


def test_upload_lists_and_deletes_a_document(tmp_path):
    client, services = build_client(tmp_path)
    try:
        uploaded = client.post(
            "/api/v1/documents/upload",
            files={"file": ("blank.pdf", make_pdf(), "application/pdf")},
        )
        assert uploaded.status_code == 201
        upload_payload = uploaded.json()
        assert upload_payload["document"]["original_filename"] == "blank.pdf"
        assert upload_payload["document"]["page_count"] == 1
        assert upload_payload["chunks_indexed"] == 0
        assert "No machine-readable text" in upload_payload["warning"]

        listing = client.get("/api/v1/documents")
        assert listing.status_code == 200
        assert listing.json()["total"] == 1

        document_id = upload_payload["document"]["document_id"]
        deleted = client.delete(f"/api/v1/documents/{document_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted_chunks"] == 2
        assert services.vector_store.deleted == [document_id]
        assert client.get("/api/v1/documents").json()["total"] == 0
    finally:
        client.__exit__(None, None, None)


def test_rejects_invalid_upload_and_oversized_upload(tmp_path):
    client, _ = build_client(tmp_path, max_upload_mb=1)
    try:
        invalid = client.post(
            "/api/v1/documents/upload",
            files={"file": ("broken.pdf", b"not a PDF", "application/pdf")},
        )
        assert invalid.status_code == 400

        oversized = client.post(
            "/api/v1/documents/upload",
            files={"file": ("large.pdf", b"x" * (1024 * 1024 + 1), "application/pdf")},
        )
        assert oversized.status_code == 413
    finally:
        client.__exit__(None, None, None)


def test_duplicate_upload_returns_existing_document_with_ok_status(tmp_path):
    client, _ = build_client(tmp_path)
    try:
        payload = {"file": ("blank.pdf", make_pdf(), "application/pdf")}
        first = client.post("/api/v1/documents/upload", files=payload)
        second = client.post("/api/v1/documents/upload", files=payload)

        assert first.status_code == 201
        assert second.status_code == 200
        assert second.json()["duplicate"] is True
        assert second.json()["document"]["document_id"] == first.json()["document"]["document_id"]
    finally:
        client.__exit__(None, None, None)


def test_chat_validation_and_response_citations(tmp_path):
    client, _ = build_client(tmp_path, rag_service=FakeRAGService())
    try:
        invalid = client.post("/api/v1/chat/ask", json={"question": "   "})
        assert invalid.status_code == 422

        response = client.post(
            "/api/v1/chat/ask",
            json={"question": "What is stated?", "document_id": "doc-1"},
        )
        assert response.status_code == 200
        assert response.json()["answer"] == "A cited answer [S1]."
        assert response.json()["sources"][0]["filename"] == "source.pdf"
        assert response.json()["sources"][0]["page_number"] == 2
    finally:
        client.__exit__(None, None, None)


def test_chat_requires_gemini_key_when_no_rag_service_is_configured(tmp_path):
    client, _ = build_client(tmp_path)
    try:
        response = client.post("/api/v1/chat/ask", json={"question": "A question"})
        assert response.status_code == 503
        assert "GEMINI_API_KEY" in response.json()["detail"]
    finally:
        client.__exit__(None, None, None)


def test_health_reports_indexed_chunk_count(tmp_path):
    client, _ = build_client(tmp_path)
    try:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "embedding_model": "unit-test-model",
            "indexed_chunks": 3,
        }
    finally:
        client.__exit__(None, None, None)
