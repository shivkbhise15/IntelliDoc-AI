from __future__ import annotations

from pathlib import Path
from typing import Sequence

from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingService:
    """Creates normalized vectors for document chunks and user questions."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Path = Path("data/model_cache"),
        device: str = "cpu",
    ) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = SentenceTransformer(
            model_name,
            cache_folder=str(cache_dir),
            device=device,
        )
        self.model_name = model_name
        dimension = self.model.get_embedding_dimension()
        if dimension is None:
            raise RuntimeError("Embedding model did not report an output dimension")
        self.dimension = int(dimension)
        self.max_sequence_length = int(self.model.max_seq_length)
        self.tokenizer = self.model.tokenizer

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        self._validate_texts(texts)
        vectors = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding model returned an unexpected number of vectors")
        return [vector.astype(float).tolist() for vector in vectors]

    def embed_query(self, question: str) -> list[float]:
        self._validate_texts([question])
        return self.embed_documents([question])[0]

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> None:
        if any(not text.strip() for text in texts):
            raise ValueError("Texts to embed must not be empty")
