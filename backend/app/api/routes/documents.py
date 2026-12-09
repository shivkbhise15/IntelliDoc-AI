from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Response, UploadFile, status

from app.api.dependencies import AppServices, get_services
from app.schemas.api import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentSummary,
    DocumentUploadResponse,
)
from app.services.document_service import DocumentValidationError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=status.HTTP_201_CREATED)
def upload_document(
    file: UploadFile,
    response: Response,
    services: AppServices = Depends(get_services),
) -> DocumentUploadResponse:
    max_bytes = services.settings.max_upload_mb * 1024 * 1024
    contents = file.file.read(max_bytes + 1)
    if len(contents) > max_bytes:
        raise HTTPException(status_code=413, detail="Uploaded PDF exceeds the configured size limit")

    try:
        ingested = services.document_service.ingest_pdf(contents, file.filename or "")
    except DocumentValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        chunks = services.chunking_service.chunk_pages(
            ingested.pages,
            document_id=ingested.record.document_id,
        )
        vectors = services.embedding_service.embed_documents([chunk.text for chunk in chunks])
        indexed_count = services.vector_store.add_chunks(
            chunks,
            vectors,
            source_filename=ingested.record.original_filename,
        )
    except Exception as exc:
        logger.exception("Failed to index uploaded document %s", ingested.record.document_id)
        if not ingested.duplicate:
            try:
                services.vector_store.delete_document(ingested.record.document_id)
                services.document_service.delete_document_files(ingested.record.document_id)
            except Exception:
                logger.exception("Failed to roll back document %s", ingested.record.document_id)
        raise HTTPException(
            status_code=500,
            detail="PDF was accepted but could not be indexed; please retry",
        ) from exc

    if ingested.duplicate:
        response.status_code = status.HTTP_200_OK
    warning = None
    if indexed_count == 0:
        warning = "No machine-readable text was extracted, so no chunks were indexed."
    logger.info(
        "Upload complete document_id=%s chunks=%d duplicate=%s",
        ingested.record.document_id,
        indexed_count,
        ingested.duplicate,
    )
    return DocumentUploadResponse(
        document=DocumentSummary.model_validate(ingested.record),
        chunks_indexed=indexed_count,
        duplicate=ingested.duplicate,
        warning=warning,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    services: AppServices = Depends(get_services),
) -> DocumentListResponse:
    documents = [
        DocumentSummary.model_validate(record)
        for record in services.document_service.list_documents()
    ]
    return DocumentListResponse(documents=documents, total=len(documents))


@router.delete("/{document_id}", response_model=DocumentDeleteResponse)
def delete_document(
    document_id: str,
    services: AppServices = Depends(get_services),
) -> DocumentDeleteResponse:
    record = services.document_service.get_document(document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found")
    deleted_chunks = services.vector_store.delete_document(record.document_id)
    services.document_service.delete_document_files(record.document_id)
    logger.info("Deleted document_id=%s chunks=%d", record.document_id, deleted_chunks)
    return DocumentDeleteResponse(document_id=record.document_id, deleted_chunks=deleted_chunks)
