import pytest

from app.services.rag_service import ABSTENTION_MESSAGE, RAGService
from app.services.vector_store_service import RetrievedChunk


class FakeEmbeddingService:
    def __init__(self):
        self.questions = []

    def embed_query(self, question):
        self.questions.append(question)
        return [0.1, 0.2]


class FakeVectorStore:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def retrieve(self, query_embedding, top_k, document_id=None):
        self.calls.append((query_embedding, top_k, document_id))
        return self.results


class FakeLLMService:
    def __init__(self, answer="A documented fact [S1]."):
        self.answer = answer
        self.calls = []

    def generate_answer(self, question, context):
        self.calls.append((question, context))
        return self.answer


def retrieved(chunk_id, filename, page, document_id="doc-1"):
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=f"Evidence from page {page}.",
        document_id=document_id,
        source_filename=filename,
        page_number=page,
        chunk_index=0,
        distance=0.1,
        similarity=0.9,
    )


def test_rag_orchestrates_retrieval_context_generation_and_citations():
    embedding = FakeEmbeddingService()
    vector_store = FakeVectorStore(
        [retrieved("chunk-1", "report.pdf", 2), retrieved("chunk-2", "report.pdf", 3)]
    )
    llm = FakeLLMService("The report states a fact [S1]. [S99]")
    service = RAGService(embedding, vector_store, llm, retrieval_top_k=4)

    response = service.ask("What does the report say?", document_id="doc-1")

    assert embedding.questions == ["What does the report say?"]
    assert vector_store.calls == [([0.1, 0.2], 4, "doc-1")]
    assert "[S1] File: report.pdf | Page: 2" in llm.calls[0][1]
    assert "Evidence from page 3." in llm.calls[0][1]
    assert response.answer == "The report states a fact [S1]."
    assert [(source.source_id, source.page_number) for source in response.sources] == [("S1", 2)]
    assert response.retrieved_count == 2
    assert response.abstained is False


def test_rag_abstains_without_calling_llm_when_nothing_is_retrieved():
    llm = FakeLLMService()
    service = RAGService(FakeEmbeddingService(), FakeVectorStore([]), llm)

    response = service.ask("What does the document say?")

    assert response.answer == ABSTENTION_MESSAGE
    assert response.sources == []
    assert response.retrieved_count == 0
    assert response.abstained is True
    assert llm.calls == []


def test_rag_abstains_when_model_returns_no_valid_citation():
    service = RAGService(
        FakeEmbeddingService(),
        FakeVectorStore([retrieved("chunk-1", "report.pdf", 2)]),
        FakeLLMService("An uncited claim."),
    )

    response = service.ask("Question?")

    assert response.answer == ABSTENTION_MESSAGE
    assert response.sources == []
    assert response.abstained is True


def test_rag_abstains_for_blank_question():
    service = RAGService(FakeEmbeddingService(), FakeVectorStore([]), FakeLLMService())

    with pytest.raises(ValueError, match="question must not be empty"):
        service.ask(" ")
