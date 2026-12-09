from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

from tokenizers import Tokenizer as TokenizerBackend

from app.services.document_service import ExtractedPage


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = ...) -> list[int]: ...

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = ...,
        clean_up_tokenization_spaces: bool = ...,
    ) -> str: ...


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str
    document_id: str
    page_number: int
    chunk_index: int
    token_count: int


class ChunkingService:
    """Splits each extracted page using the embedding model's own tokenizer."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        chunk_size: int = 250,
        overlap: int = 50,
        max_sequence_length: int | None = 256,
        special_token_count: int = 2,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be between zero and chunk_size - 1")
        if special_token_count < 0:
            raise ValueError("special_token_count cannot be negative")
        if max_sequence_length is not None and chunk_size + special_token_count > max_sequence_length:
            raise ValueError("chunk_size plus special tokens exceeds the model sequence limit")
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.overlap = overlap
        backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)
        self._backend_tokenizer = None
        if backend_tokenizer is not None:
            self._backend_tokenizer = TokenizerBackend.from_str(backend_tokenizer.to_str())
            self._backend_tokenizer.no_truncation()

    def chunk_pages(
        self, pages: Sequence[ExtractedPage], document_id: str
    ) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        stride = self.chunk_size - self.overlap

        for page in pages:
            token_ids = self._encode_without_special_tokens(page.text)
            page_chunk_index = 0
            for start in range(0, len(token_ids), stride):
                window = token_ids[start : start + self.chunk_size]
                if not window:
                    break
                text = self.tokenizer.decode(
                    window,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                ).strip()
                if text:
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{document_id}:p{page.page_number}:c{page_chunk_index}",
                            text=text,
                            document_id=document_id,
                            page_number=page.page_number,
                            chunk_index=page_chunk_index,
                            token_count=len(window),
                        )
                    )
                    page_chunk_index += 1
                if start + self.chunk_size >= len(token_ids):
                    break
        return chunks

    def _encode_without_special_tokens(self, text: str) -> list[int]:
        # Hugging Face's high-level wrapper warns when a whole page exceeds the
        # model input limit, even though this service intentionally windows it.
        if self._backend_tokenizer is not None:
            return self._backend_tokenizer.encode(text, add_special_tokens=False).ids
        return self.tokenizer.encode(text, add_special_tokens=False)
