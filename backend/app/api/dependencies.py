from __future__ import annotations

import logging
from dataclasses import dataclass, field
from threading import Lock

from fastapi import Request

from app.core.config import Settings
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.rag_service import RAGService
from app.services.vector_store_service import VectorStoreService

logger = logging.getLogger(__name__)


@dataclass
class AppServices:
    settings: Settings
    document_service: DocumentService
    chunking_service: ChunkingService
    embedding_service: EmbeddingService
    vector_store: VectorStoreService
    rag_service: RAGService | None = None
    _rag_service_lock: Lock = field(default_factory=Lock, repr=False)

    def get_rag_service(self) -> RAGService:
        if self.rag_service is None:
            with self._rag_service_lock:
                if self.rag_service is None:
                    llm_service = LLMService(settings=self.settings)
                    self.rag_service = RAGService(
                        self.embedding_service,
                        self.vector_store,
                        llm_service,
                        retrieval_top_k=self.settings.retrieval_top_k,
                    )
        return self.rag_service


def build_services(settings: Settings) -> AppServices:
    embedding_service = EmbeddingService(
        model_name=settings.embedding_model,
        cache_dir=settings.model_cache_dir,
    )
    document_service = DocumentService(
        settings.upload_dir,
        max_upload_bytes=settings.max_upload_mb * 1024 * 1024,
    )
    chunking_service = ChunkingService(
        embedding_service.tokenizer,
        chunk_size=settings.chunk_size_tokens,
        overlap=settings.chunk_overlap_tokens,
        max_sequence_length=embedding_service.max_sequence_length,
    )
    vector_store = VectorStoreService(
        settings.chroma_dir,
        collection_name=settings.chroma_collection,
        embedding_dimension=embedding_service.dimension,
    )
    logger.info("Application services initialized with %s", embedding_service.model_name)
    return AppServices(
        settings=settings,
        document_service=document_service,
        chunking_service=chunking_service,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


def get_services(request: Request) -> AppServices:
    return request.app.state.services
