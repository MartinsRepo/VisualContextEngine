"""FastAPI route definitions for camera capture, vision inference, and extracted features."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from visual_context_engine.api.schemas import (
    CameraStartRequest,
    CameraStatusResponse,
    FeaturesHistoryResponse,
    FeaturesLatestResponse,
    VisionLatestResponse,
    VisionStartRequest,
    VisionStatusResponse,
)
from visual_context_engine.camera.capture import CameraOpenError
from visual_context_engine.session.manager import SessionManager
from visual_context_engine.vision.face_landmarker import (
    ModelInitializationError,
    VisionError,
)

router = APIRouter(prefix="/camera", tags=["camera"])
vision_router = APIRouter(prefix="/vision", tags=["vision"])
features_router = APIRouter(prefix="/features", tags=["features"])


def get_session_manager(request: Request) -> SessionManager:
    """Resolve the application's SessionManager instance."""
    return request.app.state.session_manager


@router.post(
    "/start",
    response_model=CameraStatusResponse,
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": CameraStatusResponse,
            "description": "Camera device is unavailable, inaccessible, or failed to open.",
        }
    },
)
def start_camera(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
    payload: Annotated[CameraStartRequest | None, Body()] = None,
) -> CameraStatusResponse | JSONResponse:
    """Open the configured webcam and start background frame capture."""
    try:
        cam_status = manager.start_camera(
            device=payload.device if payload else None,
            width=payload.width if payload else None,
            height=payload.height if payload else None,
            fps=payload.fps if payload else None,
        )
    except CameraOpenError:
        error_status = CameraStatusResponse.from_camera_status(manager.get_camera_status())
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=error_status.model_dump(mode="json"),
        )

    return CameraStatusResponse.from_camera_status(cam_status)


@router.get("/status", response_model=CameraStatusResponse)
def get_camera_status(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> CameraStatusResponse:
    """Return structured camera telemetry without exposing raw video frames."""
    return CameraStatusResponse.from_camera_status(manager.get_camera_status())


@router.post("/stop", response_model=CameraStatusResponse)
def stop_camera(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> CameraStatusResponse:
    """Stop vision inference (if active), stop background capture, and release the camera."""
    return CameraStatusResponse.from_camera_status(manager.stop_camera())


@vision_router.post(
    "/start",
    response_model=VisionStatusResponse,
    responses={
        status.HTTP_409_CONFLICT: {
            "description": "Camera must be running before starting Face Landmarker inference.",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": VisionStatusResponse,
            "description": "Face Landmarker model could not be verified or initialized.",
        },
    },
)
def start_vision(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
    payload: Annotated[VisionStartRequest | None, Body()] = None,
) -> VisionStatusResponse | JSONResponse:
    """Start MediaPipe Face Landmarker inference on the active camera stream."""
    try:
        vis_status = manager.start_vision(
            model_path=payload.model_path if payload else None,
            num_faces=payload.num_faces if payload else None,
            min_face_detection_confidence=(
                payload.min_face_detection_confidence if payload else None
            ),
            min_face_presence_confidence=(
                payload.min_face_presence_confidence if payload else None
            ),
            min_tracking_confidence=payload.min_tracking_confidence if payload else None,
            output_face_blendshapes=payload.output_face_blendshapes if payload else None,
            output_facial_transformation_matrixes=(
                payload.output_facial_transformation_matrixes if payload else None
            ),
        )
    except ModelInitializationError:
        error_status = VisionStatusResponse.from_vision_status(
            manager.get_vision_status(),
            service_state=manager.get_service_state(),
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=error_status.model_dump(mode="json"),
        )
    except VisionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return VisionStatusResponse.from_vision_status(
        vis_status,
        service_state=manager.get_service_state(),
    )


@vision_router.get("/status", response_model=VisionStatusResponse)
def get_vision_status(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> VisionStatusResponse:
    """Return structured MediaPipe Face Landmarker status telemetry."""
    return VisionStatusResponse.from_vision_status(
        manager.get_vision_status(),
        service_state=manager.get_service_state(),
    )


@vision_router.get("/latest", response_model=VisionLatestResponse)
def get_latest_vision_result(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
    include_landmarks: Annotated[
        bool,
        Query(description="Include raw normalized landmarks (diagnostic option, off by default)."),
    ] = False,
) -> VisionLatestResponse:
    """Return the latest structured Face Landmarker result (no raw images)."""
    return VisionLatestResponse.from_output(
        manager.get_latest_vision_result(),
        service_state=manager.get_service_state(),
        vision_status=manager.get_vision_status(),
        include_landmarks=include_landmarks,
    )


@vision_router.post("/stop", response_model=VisionStatusResponse)
def stop_vision(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> VisionStatusResponse:
    """Stop MediaPipe Face Landmarker inference while keeping camera capture active."""
    vis_status = manager.stop_vision()
    return VisionStatusResponse.from_vision_status(
        vis_status,
        service_state=manager.get_service_state(),
    )


@features_router.get("/latest", response_model=FeaturesLatestResponse)
def get_latest_features(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> FeaturesLatestResponse:
    """Return the latest normalized facial feature snapshot (no raw images or landmarks)."""
    return FeaturesLatestResponse.from_snapshot(
        manager.get_latest_features(),
        service_state=manager.get_service_state(),
        vision_status=manager.get_vision_status(),
    )


@features_router.get("/history", response_model=FeaturesHistoryResponse)
def get_features_history(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
    window_seconds: Annotated[
        float | None,
        Query(gt=0, le=300, description="Bounded lookback window in seconds."),
    ] = None,
    max_events: Annotated[
        int,
        Query(ge=0, le=200, description="Maximum number of recent transition events to return."),
    ] = 50,
) -> FeaturesHistoryResponse:
    """Return bounded time-window temporal summaries and transition events."""
    summary = manager.get_temporal_summary(
        window_seconds=window_seconds,
        max_events=max_events,
    )
    return FeaturesHistoryResponse.from_summary(
        summary,
        service_state=manager.get_service_state(),
        vision_status=manager.get_vision_status(),
    )
