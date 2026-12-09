from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.services.document_service import DocumentService, DocumentValidationError


def make_pdf(page_texts: list[str]) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_reference = writer._add_object(font)
    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): font_reference}
                )
            }
        )
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(content)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_extracts_text_with_page_numbers_and_preserves_filename(tmp_path):
    service = DocumentService(tmp_path)

    result = service.ingest_pdf(make_pdf(["First page fact", "Second page fact"]), "research.PDF")

    assert [(page.page_number, page.text.strip()) for page in result.pages] == [
        (1, "First page fact"),
        (2, "Second page fact"),
    ]
    assert result.record.original_filename == "research.PDF"
    assert result.record.page_count == 2
    assert (tmp_path / result.record.stored_filename).exists()
    assert (tmp_path / f"{result.record.document_id}.json").exists()


def test_rejects_wrong_extension_and_invalid_pdf(tmp_path):
    service = DocumentService(tmp_path)

    with pytest.raises(DocumentValidationError, match="Only PDF"):
        service.ingest_pdf(b"%PDF-1.7", "notes.txt")
    with pytest.raises(DocumentValidationError, match="header"):
        service.ingest_pdf(b"not a PDF", "notes.pdf")
    with pytest.raises(DocumentValidationError, match="malformed"):
        service.ingest_pdf(b"%PDF-1.7\nnot a PDF document", "broken.pdf")


def test_rejects_upload_larger_than_limit(tmp_path):
    service = DocumentService(tmp_path, max_upload_bytes=8)

    with pytest.raises(DocumentValidationError, match="upload limit"):
        service.ingest_pdf(b"%PDF-1.7 content", "large.pdf")


def test_duplicate_content_returns_existing_document(tmp_path):
    service = DocumentService(tmp_path)
    pdf_bytes = make_pdf(["Same content"])

    first = service.ingest_pdf(pdf_bytes, "first.pdf")
    second = service.ingest_pdf(pdf_bytes, "renamed-copy.pdf")

    assert first.duplicate is False
    assert second.duplicate is True
    assert second.record.document_id == first.record.document_id
    assert second.record.original_filename == "first.pdf"
