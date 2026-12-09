from fastapi import APIRouter, Depends

from app.api.dependencies import AppServices, get_services
from app.schemas.api import HealthResponse

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(services: AppServices = Depends(get_services)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        embedding_model=services.embedding_service.model_name,
        indexed_chunks=services.vector_store.collection.count(),
    )
