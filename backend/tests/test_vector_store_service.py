import pytest

from app.services.chunking_service import DocumentChunk
from app.services.vector_store_service import VectorStoreService


def chunk(chunk_id, text, document_id, page_number, chunk_index=0):
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        document_id=document_id,
        page_number=page_number,
        chunk_index=chunk_index,
        token_count=len(text.split()),
    )


def test_adds_and_retrieves_relevant_chunks_with_citations(tmp_path):
    store = VectorStoreService(tmp_path / "chroma", embedding_dimension=3)
    chunks = [
        chunk("doc-a:p1:c0", "Red apples grow on trees.", "doc-a", 1),
        chunk("doc-a:p2:c0", "The ocean is blue.", "doc-a", 2),
        chunk("doc-b:p5:c0", "Apple orchards produce fruit.", "doc-b", 5),
    ]
    embeddings = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.9, 0.1, 0.0]]

    assert store.add_chunks(chunks, embeddings, "research.pdf") == 3
    results = store.retrieve([1.0, 0.0, 0.0], top_k=2)

    assert [result.chunk_id for result in results] == ["doc-a:p1:c0", "doc-b:p5:c0"]
    assert results[0].text == "Red apples grow on trees."
    assert results[0].source_filename == "research.pdf"
    assert results[0].page_number == 1
    assert results[0].distance == pytest.approx(0.0)
    assert results[0].similarity == pytest.approx(1.0)


def test_retrieval_can_filter_to_a_document(tmp_path):
    store = VectorStoreService(tmp_path / "chroma", embedding_dimension=2)
    store.add_chunks(
        [chunk("a:p1:c0", "Topic A", "a", 1), chunk("b:p1:c0", "Topic B", "b", 1)],
        [[1.0, 0.0], [0.99, 0.01]],
        "source.pdf",
    )

    results = store.retrieve([1.0, 0.0], top_k=5, document_id="b")

    assert len(results) == 1
    assert results[0].document_id == "b"


def test_deletes_only_the_requested_document_chunks(tmp_path):
    store = VectorStoreService(tmp_path / "chroma", embedding_dimension=2)
    store.add_chunks(
        [chunk("a:p1:c0", "Topic A", "a", 1), chunk("b:p1:c0", "Topic B", "b", 1)],
        [[1.0, 0.0], [0.0, 1.0]],
        "source.pdf",
    )

    assert store.delete_document("a") == 1
    remaining = store.retrieve([0.0, 1.0], top_k=5)
    assert [result.document_id for result in remaining] == ["b"]
    assert store.delete_document("missing") == 0


@pytest.mark.parametrize(
    "chunks,embeddings,filename",
    [
        ([chunk("a", "text", "a", 1)], [], "source.pdf"),
        ([chunk("a", "text", "a", 1)], [[1.0, 2.0]], ""),
    ],
)
def test_rejects_invalid_chunk_batches(tmp_path, chunks, embeddings, filename):
    store = VectorStoreService(tmp_path / "chroma", embedding_dimension=2)

    with pytest.raises(ValueError):
        store.add_chunks(chunks, embeddings, filename)


def test_rejects_embedding_dimension_mismatch(tmp_path):
    store = VectorStoreService(tmp_path / "chroma", embedding_dimension=3)

    with pytest.raises(ValueError, match="Expected 3-dimensional"):
        store.add_chunks([chunk("a", "text", "a", 1)], [[1.0, 2.0]], "source.pdf")
