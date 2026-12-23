"""REST API layer (routes and structured JSON schemas)."""

from visual_context_engine.api.routes import features_router, router, vision_router
from visual_context_engine.api.schemas import (
    CameraStartRequest,
    CameraStatusResponse,
    EyeFeaturesSchema,
    FeatureQualitySchema,
    FeaturesLatestResponse,
    GazeEstimateSchema,
    HeadPoseSchema,
    HealthResponse,
    LandmarkPointSchema,
    MouthFeaturesSchema,
    VisionLatestResponse,
    VisionStartRequest,
    VisionStatusResponse,
)

__all__ = [
    "CameraStartRequest",
    "CameraStatusResponse",
    "EyeFeaturesSchema",
    "FeatureQualitySchema",
    "FeaturesLatestResponse",
    "GazeEstimateSchema",
    "HeadPoseSchema",
    "HealthResponse",
    "LandmarkPointSchema",
    "MouthFeaturesSchema",
    "VisionLatestResponse",
    "VisionStartRequest",
    "VisionStatusResponse",
    "features_router",
    "router",
    "vision_router",
]
