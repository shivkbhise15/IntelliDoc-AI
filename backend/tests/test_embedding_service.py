import numpy as np
import pytest

from app.services import embedding_service


class FakeModel:
    tokenizer = object()
    max_seq_length = 256

    def __init__(self):
        self.calls = []

    def get_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return np.array([[0.6, 0.8] for _ in texts], dtype=np.float32)


def test_documents_and_questions_use_normalized_same_space(monkeypatch, tmp_path):
    fake_model = FakeModel()
    monkeypatch.setattr(embedding_service, "SentenceTransformer", lambda *args, **kwargs: fake_model)
    service = embedding_service.EmbeddingService(cache_dir=tmp_path)

    document_vectors = service.embed_documents(["document text"])
    query_vector = service.embed_query("question text")

    assert service.dimension == 2
    assert service.tokenizer is fake_model.tokenizer
    assert document_vectors == [[pytest.approx(0.6), pytest.approx(0.8)]]
    assert query_vector == [pytest.approx(0.6), pytest.approx(0.8)]
    assert all(call[1]["normalize_embeddings"] is True for call in fake_model.calls)


def test_rejects_blank_text_and_returns_empty_for_no_documents(monkeypatch, tmp_path):
    fake_model = FakeModel()
    monkeypatch.setattr(embedding_service, "SentenceTransformer", lambda *args, **kwargs: fake_model)
    service = embedding_service.EmbeddingService(cache_dir=tmp_path)

    assert service.embed_documents([]) == []
    with pytest.raises(ValueError, match="must not be empty"):
        service.embed_query("   ")
