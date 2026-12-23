"""FastAPI route definitions for versioned /v1 sessions, auth, and legacy control endpoints."""

from __future__ import annotations

import hmac
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request, Security, status
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from visual_context_engine.api.schemas import (
    ActiveSessionResponse,
    ApiErrorResponse,
    CameraStartRequest,
    CameraStatusResponse,
    FeaturesHistoryResponse,
    FeaturesLatestResponse,
    SessionAnalysisRequest,
    SessionCreateRequest,
    SessionDeleteResponse,
    SessionFeaturesHistoryResponse,
    SessionFeaturesLatestResponse,
    SessionResponse,
    VisionLatestResponse,
    VisionStartRequest,
    VisionStatusResponse,
)
from visual_context_engine.camera.capture import CameraOpenError
from visual_context_engine.config import Settings
from visual_context_engine.session.manager import (
    SessionAlreadyActiveError,
    SessionManager,
    SessionNotFoundError,
)
from visual_context_engine.vision.face_landmarker import (
    ModelInitializationError,
    VisionError,
)

bearer_scheme = HTTPBearer(auto_error=False)
api_key_scheme = APIKeyHeader(name="X-API-Key", auto_error=False)


class ApiError(Exception):
    """Structured API error converted into ApiErrorResponse JSON."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | list[Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers


def get_session_manager(request: Request) -> SessionManager:
    """Resolve the application's SessionManager instance."""
    return request.app.state.session_manager


def require_api_auth(
    request: Request,
    bearer: Annotated[HTTPAuthorizationCredentials | None, Security(bearer_scheme)] = None,
    api_key: Annotated[str | None, Security(api_key_scheme)] = None,
) -> None:
    """Enforce optional Bearer or X-API-Key token authentication when configured."""
    settings: Settings = request.app.state.settings
    expected_token = settings.api_auth_token
    if not expected_token:
        return

    provided_token: str | None = None
    if bearer is not None and bearer.scheme.lower() == "bearer":
        provided_token = bearer.credentials
    elif api_key:
        provided_token = api_key

    if not provided_token or not hmac.compare_digest(provided_token, expected_token):
        raise ApiError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="unauthorized",
            message="Missing or invalid API authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


_AUTH_DEP = [Depends(require_api_auth)]

router = APIRouter(prefix="/camera", tags=["camera"], dependencies=_AUTH_DEP)
vision_router = APIRouter(prefix="/vision", tags=["vision"], dependencies=_AUTH_DEP)
features_router = APIRouter(prefix="/features", tags=["features"], dependencies=_AUTH_DEP)
v1_router = APIRouter(prefix="/v1", tags=["v1-sessions"], dependencies=_AUTH_DEP)


# ----------------------------------------------------------------------
# Versioned /v1 Session & Feature Contract (M6)
# ----------------------------------------------------------------------


@v1_router.get(
    "/sessions",
    response_model=ActiveSessionResponse,
    responses={status.HTTP_401_UNAUTHORIZED: {"model": ApiErrorResponse}},
)
def get_active_session(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> ActiveSessionResponse:
    """Return the currently active session, or null when the service is stopped."""
    info = manager.get_active_session()
    return ActiveSessionResponse(
        active_session=SessionResponse.from_session_info(info) if info is not None else None
    )


@v1_router.post(
    "/sessions",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ApiErrorResponse},
        status.HTTP_409_CONFLICT: {"model": ApiErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ApiErrorResponse},
    },
)
def create_session(
    manager: Annotated[SessionManager, Depends(get_session_manager)],
    payload: Annotated[SessionCreateRequest | None, Body()] = None,
) -> SessionResponse:
    """Open the configured camera and create a new isolated session."""
    req = payload or SessionCreateRequest()
    try:
        info = manager.create_session(
            device=req.device,
            width=req.width,
            height=req.height,
            fps=req.fps,
            start_analysis=req.start_analysis,
            model_path=req.model_path,
            num_faces=req.num_faces,
            output_face_blendshapes=req.output_face_blendshapes,
            output_facial_transformation_matrixes=req.output_facial_transformation_matrixes,
        )
    except SessionAlreadyActiveError as exc:
        raise ApiError(
            status_code=status.HTTP_409_CONFLICT,
            code="session_already_active",
            message=str(exc),
        ) from exc
    except CameraOpenError as exc:
        raise ApiError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="camera_open_failed",
            message=str(exc),
        ) from exc
    except ModelInitializationError as exc:
        raise ApiError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="model_initialization_failed",
            message=str(exc),
        ) from exc

    return SessionResponse.from_session_info(info)


@v1_router.get(
    "/sessions/{session_id}",
    response_model=SessionResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ApiErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ApiErrorResponse},
    },
)
def get_session(
    session_id: str,
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> SessionResponse:
    """Return session, camera, and analysis state for an active session."""
    try:
        info = manager.get_session(session_id)
    except SessionNotFoundError as exc:
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="session_not_found",
            message=str(exc),
        ) from exc
    return SessionResponse.from_session_info(info)


@v1_router.post(
    "/sessions/{session_id}/analysis",
    response_model=SessionResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ApiErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ApiErrorResponse},
        status.HTTP_409_CONFLICT: {"model": ApiErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ApiErrorResponse},
    },
)
def set_session_analysis(
    session_id: str,
    payload: SessionAnalysisRequest,
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> SessionResponse:
    """Enable (resume) or pause MediaPipe inference within the same session."""
    try:
        info = manager.set_session_analysis(
            session_id,
            enabled=payload.enabled,
            model_path=payload.model_path,
            num_faces=payload.num_faces,
            min_face_detection_confidence=payload.min_face_detection_confidence,
            min_face_presence_confidence=payload.min_face_presence_confidence,
            min_tracking_confidence=payload.min_tracking_confidence,
            output_face_blendshapes=payload.output_face_blendshapes,
            output_facial_transformation_matrixes=payload.output_facial_transformation_matrixes,
        )
    except SessionNotFoundError as exc:
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="session_not_found",
            message=str(exc),
        ) from exc
    except ModelInitializationError as exc:
        raise ApiError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="model_initialization_failed",
            message=str(exc),
        ) from exc
    except VisionError as exc:
        raise ApiError(
            status_code=status.HTTP_409_CONFLICT,
            code="camera_not_running",
            message=str(exc),
        ) from exc

    return SessionResponse.from_session_info(info)


@v1_router.get(
    "/sessions/{session_id}/features/latest",
    response_model=SessionFeaturesLatestResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ApiErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ApiErrorResponse},
    },
)
def get_session_latest_features(
    session_id: str,
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> SessionFeaturesLatestResponse:
    """Return latest normalized features with explicit freshness/staleness semantics."""
    try:
        info, snapshot, freshness = manager.get_session_latest_features(session_id)
    except SessionNotFoundError as exc:
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="session_not_found",
            message=str(exc),
        ) from exc
    return SessionFeaturesLatestResponse.from_session_snapshot(info, snapshot, freshness)


@v1_router.get(
    "/sessions/{session_id}/features/history",
    response_model=SessionFeaturesHistoryResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ApiErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ApiErrorResponse},
    },
)
def get_session_features_history(
    session_id: str,
    manager: Annotated[SessionManager, Depends(get_session_manager)],
    window_seconds: Annotated[
        float | None,
        Query(gt=0, le=300, description="Bounded lookback window in seconds."),
    ] = None,
    max_events: Annotated[
        int,
        Query(ge=0, le=200, description="Maximum number of recent transition events to return."),
    ] = 50,
) -> SessionFeaturesHistoryResponse:
    """Return bounded time-window feature aggregates and transition events for a session."""
    try:
        info, summary, freshness = manager.get_session_features_history(
            session_id,
            window_seconds=window_seconds,
            max_events=max_events,
        )
    except SessionNotFoundError as exc:
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="session_not_found",
            message=str(exc),
        ) from exc
    return SessionFeaturesHistoryResponse.from_session_summary(info, summary, freshness)


@v1_router.delete(
    "/sessions/{session_id}",
    response_model=SessionDeleteResponse,
    responses={
        status.HTTP_401_UNAUTHORIZED: {"model": ApiErrorResponse},
        status.HTTP_404_NOT_FOUND: {"model": ApiErrorResponse},
    },
)
def delete_session(
    session_id: str,
    manager: Annotated[SessionManager, Depends(get_session_manager)],
) -> SessionDeleteResponse:
    """Stop inference and camera capture, clear session temporal state, and invalidate session."""
    try:
        info = manager.delete_session(session_id)
    except SessionNotFoundError as exc:
        raise ApiError(
            status_code=status.HTTP_404_NOT_FOUND,
            code="session_not_found",
            message=str(exc),
        ) from exc
    return SessionDeleteResponse(
        session_id=info.session_id,
        state=info.state,
        closed=True,
    )


# ----------------------------------------------------------------------
# Direct Camera / Vision / Feature Endpoints (M2–M5 compatibility)
# ----------------------------------------------------------------------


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
