"""Pydantic API schemas (structured JSON telemetry only; never raw video frames)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from visual_context_engine.camera.capture import CameraState, CameraStatus
from visual_context_engine.session.manager import SessionState
from visual_context_engine.vision.face_landmarker import (
    FaceLandmarkerOutput,
    VisionState,
    VisionStatus,
)


class HealthResponse(BaseModel):
    """Basic service health payload."""

    status: str
    service: str
    version: str


class CameraStartRequest(BaseModel):
    """Optional configuration overrides when starting camera capture."""

    device: int | str | None = Field(
        default=None,
        description="Camera device index (e.g. 0) or V4L2 path (e.g. /dev/video0).",
    )
    width: int | None = Field(default=None, gt=0, description="Requested frame width in pixels.")
    height: int | None = Field(default=None, gt=0, description="Requested frame height in pixels.")
    fps: float | None = Field(default=None, gt=0, description="Requested capture frame rate.")

    @field_validator("device", mode="before")
    @classmethod
    def _normalize_device(cls, value: int | str | None) -> int | str | None:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                raise ValueError("Camera device path must not be empty")
            if stripped.isdigit():
                return int(stripped)
            return stripped
        return value


class CameraStatusResponse(BaseModel):
    """Structured telemetry for camera capture (contains no image or frame bytes)."""

    state: CameraState
    running: bool
    device: int | str
    frame_count: int
    dropped_frames: int
    overwritten_frames: int
    fps: float
    configured_width: int
    configured_height: int
    configured_fps: float
    last_frame_timestamp: str | None
    started_at: str | None
    error: str | None

    @classmethod
    def from_camera_status(cls, status: CameraStatus) -> CameraStatusResponse:
        """Convert internal CameraStatus dataclass to JSON-serializable response model."""
        return cls(
            state=status.state,
            running=status.state == CameraState.RUNNING,
            device=status.device,
            frame_count=status.frame_count,
            dropped_frames=status.dropped_frames,
            overwritten_frames=status.overwritten_frames,
            fps=status.actual_fps,
            configured_width=status.configured_width,
            configured_height=status.configured_height,
            configured_fps=status.configured_fps,
            last_frame_timestamp=(
                status.last_frame_timestamp.isoformat()
                if status.last_frame_timestamp is not None
                else None
            ),
            started_at=status.started_at.isoformat() if status.started_at is not None else None,
            error=status.error,
        )


class VisionStartRequest(BaseModel):
    """Optional configuration overrides when starting Face Landmarker inference."""

    model_path: str | None = Field(default=None, min_length=1)
    num_faces: int | None = Field(default=None, ge=1, le=5)
    min_face_detection_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    min_face_presence_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    min_tracking_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    output_face_blendshapes: bool | None = None
    output_facial_transformation_matrixes: bool | None = None


class VisionStatusResponse(BaseModel):
    """Structured operational telemetry for MediaPipe Face Landmarker (no raw images)."""

    service_state: SessionState
    state: VisionState
    running: bool
    model_path: str
    processed_frames: int
    faces_detected_frames: int
    no_face_frames: int
    inference_errors: int
    inference_fps: float
    last_inference_ms: float | None
    last_frame_sequence: int | None
    last_frame_timestamp: str | None
    face_present: bool | None
    landmark_count: int
    has_blendshapes: bool
    has_transformation_matrix: bool
    started_at: str | None
    error: str | None

    @classmethod
    def from_vision_status(
        cls,
        status: VisionStatus,
        *,
        service_state: SessionState,
    ) -> VisionStatusResponse:
        return cls(
            service_state=service_state,
            state=status.state,
            running=status.state == VisionState.RUNNING,
            model_path=status.model_path,
            processed_frames=status.processed_frames,
            faces_detected_frames=status.faces_detected_frames,
            no_face_frames=status.no_face_frames,
            inference_errors=status.inference_errors,
            inference_fps=status.inference_fps,
            last_inference_ms=status.last_inference_ms,
            last_frame_sequence=status.last_frame_sequence,
            last_frame_timestamp=(
                status.last_frame_timestamp.isoformat()
                if status.last_frame_timestamp is not None
                else None
            ),
            face_present=status.face_present,
            landmark_count=status.landmark_count,
            has_blendshapes=status.has_blendshapes,
            has_transformation_matrix=status.has_transformation_matrix,
            started_at=status.started_at.isoformat() if status.started_at is not None else None,
            error=status.error,
        )


class LandmarkPointSchema(BaseModel):
    """Diagnostic normalized 3D landmark point (returned only when explicitly requested)."""

    x: float
    y: float
    z: float
    visibility: float | None = None
    presence: float | None = None


class VisionLatestResponse(BaseModel):
    """Latest structured Face Landmarker snapshot (raw landmarks omitted by default)."""

    available: bool
    service_state: SessionState
    vision_state: VisionState
    frame_sequence: int | None = None
    captured_at: str | None = None
    processed_at: str | None = None
    inference_time_ms: float | None = None
    face_present: bool | None = None
    face_count: int = 0
    landmark_count: int = 0
    blendshapes: dict[str, float] = Field(default_factory=dict)
    transformation_matrix: list[list[float]] | None = None
    landmarks: list[LandmarkPointSchema] | None = None
    error: str | None = None

    @classmethod
    def from_output(
        cls,
        output: FaceLandmarkerOutput | None,
        *,
        service_state: SessionState,
        vision_status: VisionStatus,
        include_landmarks: bool = False,
    ) -> VisionLatestResponse:
        if output is None:
            return cls(
                available=False,
                service_state=service_state,
                vision_state=vision_status.state,
                error=vision_status.error,
            )

        landmarks_payload: list[LandmarkPointSchema] | None = None
        if include_landmarks and output.landmarks:
            landmarks_payload = [
                LandmarkPointSchema(
                    x=pt.x,
                    y=pt.y,
                    z=pt.z,
                    visibility=pt.visibility,
                    presence=pt.presence,
                )
                for pt in output.landmarks
            ]

        matrix_payload = (
            [list(row) for row in output.transformation_matrix]
            if output.transformation_matrix is not None
            else None
        )

        return cls(
            available=True,
            service_state=service_state,
            vision_state=vision_status.state,
            frame_sequence=output.frame_sequence,
            captured_at=output.captured_at.isoformat(),
            processed_at=output.processed_at.isoformat(),
            inference_time_ms=output.inference_time_ms,
            face_present=output.face_present,
            face_count=output.face_count,
            landmark_count=output.landmark_count,
            blendshapes=dict(output.blendshapes),
            transformation_matrix=matrix_payload,
            landmarks=landmarks_payload,
            error=vision_status.error,
        )
