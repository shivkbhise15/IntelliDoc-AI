import pytest

from app.services.chunking_service import ChunkingService
from app.services.document_service import ExtractedPage


class WordTokenizer:
    """Test tokenizer: one whitespace-separated word represents one token."""

    def __init__(self):
        self.word_to_id: dict[str, int] = {}
        self.id_to_word: dict[int, str] = {}

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        token_ids = []
        for word in text.split():
            if word not in self.word_to_id:
                token_id = len(self.word_to_id) + 1
                self.word_to_id[word] = token_id
                self.id_to_word[token_id] = word
            token_ids.append(self.word_to_id[word])
        return token_ids

    def decode(
        self,
        token_ids,
        *,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        return " ".join(self.id_to_word[token_id] for token_id in token_ids)


def test_chunks_use_token_windows_with_configured_overlap():
    service = ChunkingService(WordTokenizer(), chunk_size=4, overlap=2)
    page = ExtractedPage(page_number=3, text="zero one two three four five six seven eight nine")

    chunks = service.chunk_pages([page], document_id="doc-1")

    assert [chunk.text for chunk in chunks] == [
        "zero one two three",
        "two three four five",
        "four five six seven",
        "six seven eight nine",
    ]
    assert [chunk.token_count for chunk in chunks] == [4, 4, 4, 4]
    assert all(chunk.page_number == 3 for chunk in chunks)
    assert [chunk.chunk_id for chunk in chunks] == [
        "doc-1:p3:c0", "doc-1:p3:c1", "doc-1:p3:c2", "doc-1:p3:c3"
    ]


def test_pages_are_chunked_independently_and_empty_pages_are_skipped():
    service = ChunkingService(WordTokenizer(), chunk_size=2, overlap=0)

    chunks = service.chunk_pages(
        [ExtractedPage(page_number=1, text=" "), ExtractedPage(page_number=2, text="alpha beta")],
        document_id="doc-2",
    )

    assert len(chunks) == 1
    assert chunks[0].page_number == 2
    assert chunks[0].text == "alpha beta"


@pytest.mark.parametrize("chunk_size,overlap", [(0, 0), (4, -1), (4, 4), (255, 0)])
def test_rejects_invalid_chunk_configuration(chunk_size, overlap):
    with pytest.raises(ValueError):
        ChunkingService(WordTokenizer(), chunk_size=chunk_size, overlap=overlap)
