import json
from pathlib import Path
from types import SimpleNamespace

from scripts.evaluate_rag import evaluate_answer

DATASET = Path(__file__).resolve().parents[1] / "docs" / "evaluation_dataset.json"


def test_benchmark_has_ten_questions_and_two_abstention_cases():
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))

    assert len(dataset["questions"]) == 10
    assert sum(question["should_abstain"] for question in dataset["questions"]) == 2
    assert all(question["expected_sources"] for question in dataset["questions"] if not question["should_abstain"])


def test_answer_evaluator_scores_keywords_and_valid_citations():
    question = {
        "should_abstain": False,
        "expected_answer_keywords": ["six hours", "30 days"],
        "expected_sources": [{"filename": "guide.pdf", "page_number": 3}],
    }
    response = SimpleNamespace(
        answer="Backups run every six hours and remain for 30 days.",
        abstained=False,
        sources=[SimpleNamespace(filename="guide.pdf", page_number=3)],
    )

    result = evaluate_answer(response, question)

    assert result["keyword_coverage"] == 1.0
    assert result["citation_precision"] == 1.0
    assert result["expected_citation_recall"] == 1.0
    assert result["abstention_correct"] is True


def test_answer_evaluator_flags_wrong_citation_and_missing_abstention():
    question = {
        "should_abstain": True,
        "expected_answer_keywords": [],
        "expected_sources": [],
    }
    response = SimpleNamespace(
        answer="The office is in London.",
        abstained=False,
        sources=[SimpleNamespace(filename="guide.pdf", page_number=1)],
    )

    result = evaluate_answer(response, question)

    assert result["abstention_correct"] is False
    assert result["citation_precision"] == 0.0
    assert result["expected_citation_recall"] is None
    assert result["keyword_coverage"] is None
