from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import chromadb
from app.services.chunking_service import DocumentChunk


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    document_id: str
    source_filename: str
    page_number: int
    chunk_index: int
    distance: float
    similarity: float


class VectorStoreService:
    """Persists chunk text, embeddings, and citation metadata in ChromaDB."""

    def __init__(
        self,
        persist_dir: Path = Path("data/chroma_db"),
        collection_name: str = "document_chunks",
        embedding_dimension: int | None = None,
    ) -> None:
        if embedding_dimension is not None and embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be greater than zero")
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_dimension = embedding_dimension
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def add_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: Sequence[Sequence[float]],
        source_filename: str,
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        if not source_filename.strip():
            raise ValueError("source_filename must not be empty")
        if not chunks:
            return 0

        dimensions = {len(vector) for vector in embeddings}
        if len(dimensions) != 1 or 0 in dimensions:
            raise ValueError("All embeddings must have the same non-zero dimension")
        actual_dimension = dimensions.pop()
        if self.embedding_dimension is not None and actual_dimension != self.embedding_dimension:
            raise ValueError(
                f"Expected {self.embedding_dimension}-dimensional embeddings, got {actual_dimension}"
            )
        if any(not chunk.text.strip() for chunk in chunks):
            raise ValueError("Chunk text must not be empty")

        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=[list(vector) for vector in embeddings],
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "document_id": chunk.document_id,
                    "source_filename": source_filename,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "token_count": chunk.token_count,
                }
                for chunk in chunks
            ],
        )
        return len(chunks)

    def retrieve(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if not query_embedding:
            raise ValueError("query_embedding must not be empty")
        if self.embedding_dimension is not None and len(query_embedding) != self.embedding_dimension:
            raise ValueError(
                f"Expected a {self.embedding_dimension}-dimensional query embedding"
            )
        count = self.collection.count()
        if count == 0:
            return []

        if document_id is not None and not document_id.strip():
            raise ValueError("document_id must not be empty")
        where = {"document_id": document_id} if document_id is not None else None
        result = self.collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=min(top_k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        return [
            RetrievedChunk(
                chunk_id=chunk_id,
                text=text,
                document_id=metadata["document_id"],
                source_filename=metadata["source_filename"],
                page_number=int(metadata["page_number"]),
                chunk_index=int(metadata["chunk_index"]),
                distance=float(distance),
                similarity=1.0 - float(distance),
            )
            for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances)
        ]

    def delete_document(self, document_id: str) -> int:
        if not document_id.strip():
            raise ValueError("document_id must not be empty")
        where = {"document_id": document_id}
        ids = self.collection.get(where=where)["ids"]
        if ids:
            self.collection.delete(where=where)
        return len(ids)
