"""FastAPI application entry point."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from visual_context_engine import __version__
from visual_context_engine.api.routes import features_router, vision_router
from visual_context_engine.api.routes import router as camera_router
from visual_context_engine.api.schemas import HealthResponse
from visual_context_engine.config import Settings, get_settings
from visual_context_engine.logging_config import configure_logging
from visual_context_engine.session.manager import SessionManager

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    session_manager: SessionManager | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    manager = session_manager or SessionManager(settings=app_settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            application.state.session_manager.shutdown()

    application = FastAPI(
        title="VisualContextEngine API",
        description="Local visual feature extraction service.",
        version=__version__,
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.session_manager = manager

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Return basic service health information."""
        return HealthResponse(
            status="ok",
            service=app_settings.service_name,
            version=__version__,
        )

    application.include_router(camera_router)
    application.include_router(vision_router)
    application.include_router(features_router)

    logger.info("Application configured (environment=%s)", app_settings.environment)
    return application


app = create_app()


def run(server: Callable[..., None] = uvicorn.run) -> None:
    """Run the API server on loopback by default."""
    server(
        "visual_context_engine.main:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    run()
