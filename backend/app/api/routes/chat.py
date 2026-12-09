from fastapi import APIRouter, Depends

from app.api.dependencies import AppServices, get_services
from app.schemas.api import ChatAskRequest, ChatAskResponse, CitationResponse

router = APIRouter(prefix="/api/v1/chat", tags=["chat"])


@router.post("/ask", response_model=ChatAskResponse)
def ask_question(
    request: ChatAskRequest,
    services: AppServices = Depends(get_services),
) -> ChatAskResponse:
    result = services.get_rag_service().ask(
        request.question,
        document_id=request.document_id,
    )
    return ChatAskResponse(
        answer=result.answer,
        sources=[
            CitationResponse(
                source_id=source.source_id,
                document_id=source.document_id,
                filename=source.filename,
                page_number=source.page_number,
            )
            for source in result.sources
        ],
        retrieved_count=result.retrieved_count,
        abstained=result.abstained,
    )
