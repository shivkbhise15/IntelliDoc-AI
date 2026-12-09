from __future__ import annotations

import hashlib
import json
import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)


class DocumentValidationError(ValueError):
    """Raised when an uploaded file cannot be accepted as a PDF."""


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class DocumentRecord:
    document_id: str
    original_filename: str
    sha256: str
    page_count: int
    stored_filename: str
    uploaded_at: str


@dataclass(frozen=True)
class IngestedDocument:
    record: DocumentRecord
    pages: list[ExtractedPage]
    duplicate: bool = False


class DocumentService:
    """Validates PDFs, extracts page text, and persists original files locally."""

    def __init__(self, upload_dir: Path, max_upload_bytes: int = 20 * 1024 * 1024) -> None:
        if max_upload_bytes <= 0:
            raise ValueError("max_upload_bytes must be greater than zero")
        self.upload_dir = upload_dir
        self.max_upload_bytes = max_upload_bytes
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def ingest_pdf(self, contents: bytes, original_filename: str) -> IngestedDocument:
        self._validate_file(contents, original_filename)
        pages = self._extract_pages(contents)
        digest = hashlib.sha256(contents).hexdigest()

        existing = self._find_by_digest(digest)
        if existing is not None:
            logger.info("Duplicate PDF upload detected: %s", existing.document_id)
            return IngestedDocument(record=existing, pages=pages, duplicate=True)

        document_id = str(uuid.uuid4())
        safe_suffix = Path(original_filename).suffix.lower() or ".pdf"
        stored_filename = f"{document_id}{safe_suffix}"
        record = DocumentRecord(
            document_id=document_id,
            original_filename=Path(original_filename).name,
            sha256=digest,
            page_count=len(pages),
            stored_filename=stored_filename,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
        )
        self._persist(contents, record)
        logger.info("Ingested PDF %s (%d pages)", document_id, len(pages))
        return IngestedDocument(record=record, pages=pages)

    def get_document(self, document_id: str) -> DocumentRecord | None:
        try:
            canonical_id = str(uuid.UUID(document_id))
        except (ValueError, AttributeError):
            return None
        metadata_path = self.upload_dir / f"{canonical_id}.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            record = DocumentRecord(**metadata)
        except (OSError, json.JSONDecodeError, TypeError):
            return None
        return record if record.document_id == canonical_id else None

    def list_documents(self) -> list[DocumentRecord]:
        records = []
        for metadata_path in self.upload_dir.glob("*.json"):
            record = self.get_document(metadata_path.stem)
            if record is not None and (self.upload_dir / record.stored_filename).is_file():
                records.append(record)
        return sorted(records, key=lambda item: item.uploaded_at, reverse=True)

    def delete_document_files(self, document_id: str) -> DocumentRecord | None:
        record = self.get_document(document_id)
        if record is None:
            return None
        if Path(record.stored_filename).name != record.stored_filename:
            raise ValueError("Stored filename metadata is invalid")
        (self.upload_dir / record.stored_filename).unlink(missing_ok=True)
        (self.upload_dir / f"{record.document_id}.json").unlink(missing_ok=True)
        logger.info("Deleted stored PDF %s", record.document_id)
        return record

    def _validate_file(self, contents: bytes, original_filename: str) -> None:
        if not original_filename or not original_filename.strip():
            raise DocumentValidationError("A filename is required")
        if Path(original_filename).suffix.lower() != ".pdf":
            raise DocumentValidationError("Only PDF files are accepted")
        if not contents:
            raise DocumentValidationError("The uploaded file is empty")
        if len(contents) > self.max_upload_bytes:
            raise DocumentValidationError(
                f"File exceeds the {self.max_upload_bytes}-byte upload limit"
            )
        if b"%PDF-" not in contents[:1024]:
            raise DocumentValidationError("The file does not have a valid PDF header")

    @staticmethod
    def _extract_pages(contents: bytes) -> list[ExtractedPage]:
        try:
            reader = PdfReader(BytesIO(contents), strict=True)
            if reader.is_encrypted:
                raise DocumentValidationError("Password-protected PDFs are not supported")
            if not reader.pages:
                raise DocumentValidationError("The PDF contains no pages")
            return [
                ExtractedPage(page_number=index + 1, text=page.extract_text() or "")
                for index, page in enumerate(reader.pages)
            ]
        except DocumentValidationError:
            raise
        except (PdfReadError, ValueError, OSError) as exc:
            raise DocumentValidationError("The PDF is malformed or cannot be read") from exc

    def _find_by_digest(self, digest: str) -> DocumentRecord | None:
        for metadata_path in self.upload_dir.glob("*.json"):
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("sha256") == digest:
                    record = DocumentRecord(**metadata)
                    if (self.upload_dir / record.stored_filename).is_file():
                        return record
            except (OSError, json.JSONDecodeError, TypeError):
                logger.warning("Skipping unreadable document metadata: %s", metadata_path)
        return None

    def _persist(self, contents: bytes, record: DocumentRecord) -> None:
        file_path = self.upload_dir / record.stored_filename
        metadata_path = self.upload_dir / f"{record.document_id}.json"
        file_tmp = file_path.with_suffix(file_path.suffix + ".tmp")
        metadata_tmp = metadata_path.with_suffix(".json.tmp")
        try:
            file_tmp.write_bytes(contents)
            metadata_tmp.write_text(
                json.dumps(asdict(record), ensure_ascii=False, indent=2), encoding="utf-8"
            )
            file_tmp.replace(file_path)
            metadata_tmp.replace(metadata_path)
        finally:
            file_tmp.unlink(missing_ok=True)
            metadata_tmp.unlink(missing_ok=True)
