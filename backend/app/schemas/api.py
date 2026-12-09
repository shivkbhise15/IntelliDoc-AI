from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: str
    original_filename: str
    page_count: int
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentSummary]
    total: int


class DocumentUploadResponse(BaseModel):
    document: DocumentSummary
    chunks_indexed: int
    duplicate: bool
    warning: str | None = None


class DocumentDeleteResponse(BaseModel):
    document_id: str
    deleted_chunks: int


class CitationResponse(BaseModel):
    source_id: str
    document_id: str
    filename: str
    page_number: int


class ChatAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10_000)
    document_id: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank")
        return value

    @field_validator("document_id")
    @classmethod
    def strip_document_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("document_id must not be blank")
        return value


class ChatAskResponse(BaseModel):
    answer: str
    sources: list[CitationResponse]
    retrieved_count: int
    abstained: bool


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    indexed_chunks: int
