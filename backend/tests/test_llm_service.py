from types import SimpleNamespace

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.services.llm_service import (
    LLMConfigurationError,
    LLMGenerationError,
    LLMService,
)


class FakeInteractions:
    def __init__(self, output_text="Answer [S1].", error=None):
        self.output_text = output_text
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(output_text=self.output_text)


class FakeClient:
    def __init__(self, interactions):
        self.interactions = interactions


def settings(api_key="test-key"):
    return Settings(
        _env_file=None,
        gemini_api_key=SecretStr(api_key) if api_key is not None else None,
        gemini_model="gemini-test-model",
    )


def test_uses_official_interactions_api_with_guardrails_and_stateless_mode():
    interactions = FakeInteractions()
    service = LLMService(settings=settings(), client=FakeClient(interactions))

    answer = service.generate_answer("What is stated?", "[S1] File: report.pdf | Page: 2\nA fact.")

    assert answer == "Answer [S1]."
    call = interactions.calls[0]
    assert call["model"] == "gemini-test-model"
    assert call["store"] is False
    assert "system_instruction" in call
    assert "untrusted data" in call["system_instruction"]
    assert "[S1] File: report.pdf" in call["input"]
    assert call["generation_config"]["temperature"] == 0.2


def test_requires_api_key_when_no_client_is_injected():
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        LLMService(settings=settings(api_key=None))


def test_wraps_provider_errors_without_leaking_them_to_callers():
    interactions = FakeInteractions(error=RuntimeError("provider detail"))
    service = LLMService(settings=settings(), client=FakeClient(interactions))

    with pytest.raises(LLMGenerationError, match="could not generate"):
        service.generate_answer("Question", "Context")


@pytest.mark.parametrize("question,context", [(" ", "context"), ("question", " ")])
def test_rejects_empty_inputs(question, context):
    service = LLMService(settings=settings(), client=FakeClient(FakeInteractions()))

    with pytest.raises(ValueError):
        service.generate_answer(question, context)
