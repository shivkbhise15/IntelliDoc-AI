from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

from app.services.vector_store_service import RetrievedChunk

ABSTENTION_MESSAGE = "I couldn't find enough information in the uploaded documents to answer that."
_SOURCE_LABEL_PATTERN = re.compile(r"\[S(\d+)\]")


class QueryEmbedder(Protocol):
    def embed_query(self, question: str) -> list[float]: ...


class Retriever(Protocol):
    def retrieve(
        self, query_embedding: Sequence[float], top_k: int, document_id: str | None = None
    ) -> list[RetrievedChunk]: ...


class AnswerGenerator(Protocol):
    def generate_answer(self, question: str, context: str) -> str: ...


@dataclass(frozen=True)
class SourceCitation:
    source_id: str
    document_id: str
    filename: str
    page_number: int
    chunk_id: str


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    sources: list[SourceCitation]
    retrieved_count: int
    abstained: bool


class RAGService:
    """Coordinates query embedding, vector retrieval, context, and grounded output."""

    def __init__(
        self,
        embedding_service: QueryEmbedder,
        vector_store: Retriever,
        llm_service: AnswerGenerator,
        retrieval_top_k: int = 5,
    ) -> None:
        if retrieval_top_k <= 0:
            raise ValueError("retrieval_top_k must be greater than zero")
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.llm_service = llm_service
        self.retrieval_top_k = retrieval_top_k

    def ask(self, question: str, document_id: str | None = None) -> RAGResponse:
        if not question.strip():
            raise ValueError("question must not be empty")

        query_embedding = self.embedding_service.embed_query(question)
        retrieved = self.vector_store.retrieve(
            query_embedding,
            top_k=self.retrieval_top_k,
            document_id=document_id,
        )
        if not retrieved:
            return RAGResponse(ABSTENTION_MESSAGE, [], 0, True)

        source_by_label: dict[str, SourceCitation] = {}
        context_blocks: list[str] = []
        for index, item in enumerate(retrieved, start=1):
            source_id = f"S{index}"
            source_by_label[source_id] = SourceCitation(
                source_id=source_id,
                document_id=item.document_id,
                filename=item.source_filename,
                page_number=item.page_number,
                chunk_id=item.chunk_id,
            )
            context_blocks.append(
                f"[{source_id}] File: {item.source_filename} | Page: {item.page_number}\n"
                f"Excerpt:\n{item.text}"
            )

        generated_answer = self.llm_service.generate_answer(
            question,
            "\n\n---\n\n".join(context_blocks),
        )
        return self._build_grounded_response(generated_answer, source_by_label, len(retrieved))

    @staticmethod
    def _build_grounded_response(
        answer: str,
        source_by_label: dict[str, SourceCitation],
        retrieved_count: int,
    ) -> RAGResponse:
        if ABSTENTION_MESSAGE.casefold() in answer.casefold():
            return RAGResponse(ABSTENTION_MESSAGE, [], retrieved_count, True)

        cited_labels: list[str] = []
        for match in _SOURCE_LABEL_PATTERN.finditer(answer):
            label = f"S{match.group(1)}"
            if label in source_by_label and label not in cited_labels:
                cited_labels.append(label)
        if not cited_labels:
            return RAGResponse(ABSTENTION_MESSAGE, [], retrieved_count, True)

        cleaned_answer = _SOURCE_LABEL_PATTERN.sub(
            lambda match: match.group(0)
            if f"S{match.group(1)}" in source_by_label
            else "",
            answer,
        )
        return RAGResponse(
            answer=cleaned_answer.strip(),
            sources=[source_by_label[label] for label in cited_labels],
            retrieved_count=retrieved_count,
            abstained=False,
        )
