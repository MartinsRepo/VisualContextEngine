"""REST API layer (routes and structured JSON schemas)."""

from visual_context_engine.api.routes import router, vision_router
from visual_context_engine.api.schemas import (
    CameraStartRequest,
    CameraStatusResponse,
    HealthResponse,
    LandmarkPointSchema,
    VisionLatestResponse,
    VisionStartRequest,
    VisionStatusResponse,
)

__all__ = [
    "CameraStartRequest",
    "CameraStatusResponse",
    "HealthResponse",
    "LandmarkPointSchema",
    "VisionLatestResponse",
    "VisionStartRequest",
    "VisionStatusResponse",
    "router",
    "vision_router",
]
