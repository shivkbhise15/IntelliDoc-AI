"""Small HTTP client for the IntelliDoc FastAPI backend."""

from __future__ import annotations

import os
from typing import Any

import httpx


class APIError(RuntimeError):
    """An API request failed with a user-displayable message."""


class IntelliDocClient:
    def __init__(self, base_url: str | None = None, timeout: float = 180.0) -> None:
        self.base_url = (base_url or os.getenv("INTELLIDOC_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            timeout = httpx.Timeout(self.timeout, connect=min(5.0, self.timeout))
            response = httpx.request(method, f"{self.base_url}{path}", timeout=timeout, **kwargs)
        except httpx.RequestError as exc:
            raise APIError(
                f"Cannot reach the IntelliDoc API at {self.base_url}. Start it with "
                "`python -m uvicorn app.main:app --app-dir backend --reload`."
            ) from exc
        if response.is_error:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            if response.status_code == 503 and "GEMINI_API_KEY" in str(detail):
                detail = "Gemini is not configured. Add GEMINI_API_KEY to the project .env, then restart the API."
            raise APIError(f"API error ({response.status_code}): {detail}")
        try:
            return response.json()
        except ValueError as exc:
            raise APIError("The API returned an invalid response.") from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/health")

    def list_documents(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/documents")

    def upload(self, filename: str, content: bytes) -> dict[str, Any]:
        return self._request(
            "POST", "/api/v1/documents/upload",
            files={"file": (filename, content, "application/pdf")},
        )

    def delete_document(self, document_id: str) -> dict[str, Any]:
        return self._request("DELETE", f"/api/v1/documents/{document_id}")

    def ask(self, question: str, document_id: str | None = None) -> dict[str, Any]:
        return self._request(
            "POST", "/api/v1/chat/ask",
            json={"question": question, "document_id": document_id},
        )
