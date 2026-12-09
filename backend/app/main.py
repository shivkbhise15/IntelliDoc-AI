from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.dependencies import AppServices, build_services
from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router
from app.api.routes.health import router as health_router
from app.core.config import Settings, get_settings
from app.services.llm_service import LLMConfigurationError, LLMGenerationError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    services: AppServices | None = None,
) -> FastAPI:
    configured_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.services = services or build_services(configured_settings)
        yield

    application = FastAPI(
        title="IntelliDoc AI",
        description="A document research API with cited, grounded answers.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.include_router(documents_router)
    application.include_router(chat_router)
    application.include_router(health_router)

    @application.exception_handler(LLMConfigurationError)
    async def llm_configuration_error_handler(
        request: Request, exc: LLMConfigurationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": "Gemini is not configured. Set GEMINI_API_KEY in .env."},
        )

    @application.exception_handler(LLMGenerationError)
    async def llm_generation_error_handler(
        request: Request, exc: LLMGenerationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"detail": "The answer provider could not complete the request."},
        )

    @application.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected internal error occurred."},
        )

    return application


app = create_app()
