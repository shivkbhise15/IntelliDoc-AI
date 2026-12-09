"""Run the small RAG benchmark against local embeddings and ChromaDB.

Without --with-llm, this evaluates retrieval only and never contacts Gemini.
With --with-llm, it also checks reference-keyword coverage, citations, and
abstention behavior using the configured Gemini model.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings  # noqa: E402
from app.services.chunking_service import ChunkingService  # noqa: E402
from app.services.document_service import ExtractedPage  # noqa: E402
from app.services.embedding_service import EmbeddingService  # noqa: E402
from app.services.llm_service import LLMConfigurationError, LLMService  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402
from app.services.vector_store_service import VectorStoreService  # noqa: E402


def _expected_source_set(question: dict[str, Any]) -> set[tuple[str, int]]:
    return {
        (source["filename"], int(source["page_number"]))
        for source in question.get("expected_sources", [])
    }


def evaluate_answer(response: Any, question: dict[str, Any]) -> dict[str, Any]:
    expected_sources = _expected_source_set(question)
    actual_sources = {
        (source.filename, int(source.page_number)) for source in response.sources
    }
    answer = response.answer.casefold()
    keywords = [term.casefold() for term in question.get("expected_answer_keywords", [])]
    matched_keywords = [term for term in keywords if term in answer]
    if question["should_abstain"]:
        citation_precision = 1.0 if not actual_sources else 0.0
    else:
        citation_precision = (
            len(actual_sources & expected_sources) / len(actual_sources)
            if actual_sources
            else 0.0
        )
    return {
        "abstention_correct": bool(response.abstained) == bool(question["should_abstain"]),
        "citation_precision": citation_precision,
        "expected_citation_recall": (
            len(actual_sources & expected_sources) / len(expected_sources)
            if expected_sources
            else None
        ),
        "keyword_coverage": len(matched_keywords) / len(keywords) if keywords else None,
        "matched_keywords": matched_keywords,
        "actual_sources": [
            {"filename": filename, "page_number": page}
            for filename, page in sorted(actual_sources)
        ],
        "abstained": bool(response.abstained),
    }


def run_evaluation(
    dataset_path: Path,
    *,
    with_llm: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    settings = Settings()
    embedding = EmbeddingService(settings.embedding_model, settings.model_cache_dir)
    chunker = ChunkingService(
        embedding.tokenizer,
        chunk_size=settings.chunk_size_tokens,
        overlap=settings.chunk_overlap_tokens,
        max_sequence_length=embedding.max_sequence_length,
    )

    llm_service = None
    llm_skip_reason = None
    if with_llm:
        try:
            llm_service = LLMService(settings=settings)
        except LLMConfigurationError as exc:
            llm_skip_reason = str(exc)

    details: list[dict[str, Any]] = []
    with TemporaryDirectory(prefix="intellidoc-eval-") as temp_dir:
        vector_store = VectorStoreService(
            Path(temp_dir) / "chroma",
            collection_name="evaluation_chunks",
            embedding_dimension=embedding.dimension,
        )
        for document in dataset["documents"]:
            pages = [
                ExtractedPage(page_number=int(page["page_number"]), text=page["text"])
                for page in document["pages"]
            ]
            chunks = chunker.chunk_pages(pages, document["document_id"])
            vectors = embedding.embed_documents([chunk.text for chunk in chunks])
            vector_store.add_chunks(chunks, vectors, document["filename"])

        rag = (
            RAGService(embedding, vector_store, llm_service, settings.retrieval_top_k)
            if llm_service
            else None
        )
        for question in dataset["questions"]:
            retrieved = vector_store.retrieve(
                embedding.embed_query(question["question"]),
                top_k=settings.retrieval_top_k,
            )
            expected_sources = _expected_source_set(question)
            retrieved_sources = {
                (item.source_filename, int(item.page_number)) for item in retrieved
            }
            expected_hit = (
                bool(expected_sources & retrieved_sources)
                if expected_sources
                else None
            )
            row: dict[str, Any] = {
                "id": question["id"],
                "question": question["question"],
                "should_abstain": bool(question["should_abstain"]),
                "retrieved": [
                    {
                        "filename": item.source_filename,
                        "page_number": item.page_number,
                        "similarity": round(item.similarity, 4),
                        "text": item.text,
                    }
                    for item in retrieved
                ],
                "expected_source_hit_at_k": expected_hit,
            }
            if rag is not None:
                row["answer"] = evaluate_answer(rag.ask(question["question"]), question)
            details.append(row)
        # Chroma keeps Windows file handles open until the client is closed.
        vector_store.client.close()

    answerable = [row for row in details if row["expected_source_hit_at_k"] is not None]
    report: dict[str, Any] = {
        "dataset": dataset["dataset_name"],
        "top_k": settings.retrieval_top_k,
        "llm_evaluation_requested": with_llm,
        "llm_evaluation_skipped_reason": llm_skip_reason,
        "metrics": {
            "retrieval_expected_source_recall_at_k": (
                sum(row["expected_source_hit_at_k"] for row in answerable) / len(answerable)
                if answerable
                else None
            ),
            "retrieval_questions_scored": len(answerable),
        },
        "results": details,
    }
    llm_rows = [row["answer"] for row in details if "answer" in row]
    if llm_rows:
        scored_keywords = [row["keyword_coverage"] for row in llm_rows if row["keyword_coverage"] is not None]
        citation_precision_values = [row["citation_precision"] for row in llm_rows]
        citation_recall_values = [row["expected_citation_recall"] for row in llm_rows if row["expected_citation_recall"] is not None]
        report["metrics"].update(
            answer_reference_keyword_coverage=(sum(scored_keywords) / len(scored_keywords) if scored_keywords else None),
            citation_precision=(sum(citation_precision_values) / len(citation_precision_values) if citation_precision_values else None),
            expected_citation_recall=(sum(citation_recall_values) / len(citation_recall_values) if citation_recall_values else None),
            abstention_accuracy=(sum(row["abstention_correct"] for row in llm_rows) / len(llm_rows)),
            generated_questions_scored=len(llm_rows),
        )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("docs/evaluation_dataset.json"),
        help="Path to the JSON question and answer dataset.",
    )
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Also call Gemini and score answer keywords, citations, and abstention.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/evaluation_results/latest.json"),
        help="Write the machine-readable report here.",
    )
    args = parser.parse_args(argv)
    report = run_evaluation(args.dataset, with_llm=args.with_llm, output_path=args.output)
    print(json.dumps(report["metrics"], indent=2))
    if report["llm_evaluation_skipped_reason"]:
        print(f"LLM metrics skipped: {report['llm_evaluation_skipped_reason']}")
    print(f"Full report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
