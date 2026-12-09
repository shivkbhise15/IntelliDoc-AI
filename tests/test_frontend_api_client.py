from __future__ import annotations

import httpx
import pytest

from frontend.api_client import APIError, IntelliDocClient


def test_upload_sends_pdf_as_file_field(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_request(method: str, url: str, **kwargs):
        captured.update(method=method, url=url, **kwargs)
        return httpx.Response(201, json={"document": {"document_id": "doc-1"}, "chunks_indexed": 4})

    monkeypatch.setattr("frontend.api_client.httpx.request", fake_request)
    result = IntelliDocClient("http://api.local").upload("paper.pdf", b"pdf bytes")

    assert result["chunks_indexed"] == 4
    assert captured["method"] == "POST"
    assert captured["url"] == "http://api.local/api/v1/documents/upload"
    assert captured["files"]["file"] == ("paper.pdf", b"pdf bytes", "application/pdf")


def test_ask_sends_question_and_optional_document_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_request(method: str, url: str, **kwargs):
        captured.update(method=method, url=url, **kwargs)
        return httpx.Response(200, json={"answer": "Grounded answer", "sources": []})

    monkeypatch.setattr("frontend.api_client.httpx.request", fake_request)
    IntelliDocClient().ask("What changed?", "doc-7")

    assert captured["json"] == {"question": "What changed?", "document_id": "doc-7"}


def test_gemini_configuration_error_has_setup_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_request(method: str, url: str, **kwargs):
        return httpx.Response(503, json={"detail": "Gemini is not configured. Set GEMINI_API_KEY in .env."})

    monkeypatch.setattr("frontend.api_client.httpx.request", fake_request)

    with pytest.raises(APIError, match="Add GEMINI_API_KEY to the project .env"):
        IntelliDocClient().ask("Question?")


def test_unreachable_api_has_startup_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_request(method: str, url: str, **kwargs):
        request = httpx.Request(method, url)
        raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr("frontend.api_client.httpx.request", fail_request)

    with pytest.raises(APIError, match="Start it with"):
        IntelliDocClient("http://127.0.0.1:8000").health()
