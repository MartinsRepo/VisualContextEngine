"""FastAPI application entry point."""

import logging
from collections.abc import Callable

import uvicorn
from fastapi import FastAPI

from visual_context_engine import __version__
from visual_context_engine.config import Settings, get_settings
from visual_context_engine.logging_config import configure_logging

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app_settings = settings or get_settings()
    configure_logging(app_settings.log_level)

    application = FastAPI(
        title="VisualContextEngine API",
        description="Local visual feature extraction service.",
        version=__version__,
    )
    application.state.settings = app_settings

    @application.get("/health", tags=["system"])
    def health() -> dict[str, str]:
        """Return basic service health information."""
        return {
            "status": "ok",
            "service": app_settings.service_name,
            "version": __version__,
        }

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
