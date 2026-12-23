"""Pydantic API schemas (structured JSON telemetry only; never raw video frames)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from visual_context_engine.camera.capture import CameraState, CameraStatus
from visual_context_engine.features.face_features import (
    FEATURE_SCHEMA_VERSION,
    FaceFeatureSnapshot,
)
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


class HeadPoseSchema(BaseModel):
    """Approximate head orientation in degrees (positive yaw=subject left, positive pitch=up)."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    source: Literal["transformation_matrix", "landmarks_fallback"]
    orientation_label: str
    is_frontal: bool


class GazeEstimateSchema(BaseModel):
    """Approximate gaze direction estimate in [-1, 1] (not a calibrated eye tracker)."""

    horizontal: float
    vertical: float
    direction_label: Literal["center", "left", "right", "up", "down", "unavailable"]
    method: Literal["iris_and_blendshapes", "iris_only", "blendshapes_only", "unavailable"]
    is_approximate: bool = True


class EyeFeaturesSchema(BaseModel):
    """Geometric eye aperture indicators (EAR, normalized 0..1), blink scores, and gaze estimate."""

    left_ear: float | None
    right_ear: float | None
    mean_ear: float | None
    left_aperture: float | None
    right_aperture: float | None
    mean_aperture: float | None
    left_blink_score: float | None
    right_blink_score: float | None
    eyes_closed_indicator: bool
    gaze_estimate: GazeEstimateSchema


class MouthFeaturesSchema(BaseModel):
    """Geometric mouth aperture (MAR, normalized 0..1) and lip-movement model scores."""

    mar: float | None
    mouth_aperture: float | None
    mouth_width_ratio: float | None
    jaw_open_score: float | None
    lip_corner_pull_score: float | None
    lip_pucker_score: float | None
    mouth_open_indicator: bool


class FeatureQualitySchema(BaseModel):
    """Signal quality metadata for the extracted features."""

    landmark_count: int
    has_iris_landmarks: bool
    has_transformation_matrix: bool
    has_blendshapes: bool
    face_scale: float | None
    quality_score: float


class FeaturesLatestResponse(BaseModel):
    """Versioned, normalized facial feature snapshot (no raw images or raw landmarks)."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    available: bool
    service_state: SessionState
    vision_state: VisionState
    frame_sequence: int | None = None
    captured_at: str | None = None
    face_present: bool | None = None
    face_count: int = 0
    head_pose: HeadPoseSchema | None = None
    eyes: EyeFeaturesSchema | None = None
    mouth: MouthFeaturesSchema | None = None
    selected_blendshapes: dict[str, float] = Field(default_factory=dict)
    quality: FeatureQualitySchema | None = None
    error: str | None = None

    @classmethod
    def from_snapshot(
        cls,
        snapshot: FaceFeatureSnapshot | None,
        *,
        service_state: SessionState,
        vision_status: VisionStatus,
    ) -> FeaturesLatestResponse:
        if snapshot is None:
            return cls(
                schema_version=FEATURE_SCHEMA_VERSION,
                available=False,
                service_state=service_state,
                vision_state=vision_status.state,
                error=vision_status.error,
            )

        head_pose = (
            HeadPoseSchema(
                yaw_deg=snapshot.head_pose.yaw_deg,
                pitch_deg=snapshot.head_pose.pitch_deg,
                roll_deg=snapshot.head_pose.roll_deg,
                source=snapshot.head_pose.source,
                orientation_label=snapshot.head_pose.orientation_label,
                is_frontal=snapshot.head_pose.is_frontal,
            )
            if snapshot.head_pose is not None
            else None
        )
        eyes = (
            EyeFeaturesSchema(
                left_ear=snapshot.eyes.left_ear,
                right_ear=snapshot.eyes.right_ear,
                mean_ear=snapshot.eyes.mean_ear,
                left_aperture=snapshot.eyes.left_aperture,
                right_aperture=snapshot.eyes.right_aperture,
                mean_aperture=snapshot.eyes.mean_aperture,
                left_blink_score=snapshot.eyes.left_blink_score,
                right_blink_score=snapshot.eyes.right_blink_score,
                eyes_closed_indicator=snapshot.eyes.eyes_closed_indicator,
                gaze_estimate=GazeEstimateSchema(
                    horizontal=snapshot.eyes.gaze_estimate.horizontal,
                    vertical=snapshot.eyes.gaze_estimate.vertical,
                    direction_label=snapshot.eyes.gaze_estimate.direction_label,
                    method=snapshot.eyes.gaze_estimate.method,
                    is_approximate=snapshot.eyes.gaze_estimate.is_approximate,
                ),
            )
            if snapshot.eyes is not None
            else None
        )
        mouth = (
            MouthFeaturesSchema(
                mar=snapshot.mouth.mar,
                mouth_aperture=snapshot.mouth.mouth_aperture,
                mouth_width_ratio=snapshot.mouth.mouth_width_ratio,
                jaw_open_score=snapshot.mouth.jaw_open_score,
                lip_corner_pull_score=snapshot.mouth.lip_corner_pull_score,
                lip_pucker_score=snapshot.mouth.lip_pucker_score,
                mouth_open_indicator=snapshot.mouth.mouth_open_indicator,
            )
            if snapshot.mouth is not None
            else None
        )
        quality = FeatureQualitySchema(
            landmark_count=snapshot.quality.landmark_count,
            has_iris_landmarks=snapshot.quality.has_iris_landmarks,
            has_transformation_matrix=snapshot.quality.has_transformation_matrix,
            has_blendshapes=snapshot.quality.has_blendshapes,
            face_scale=snapshot.quality.face_scale,
            quality_score=snapshot.quality.quality_score,
        )

        return cls(
            schema_version=snapshot.schema_version,
            available=True,
            service_state=service_state,
            vision_state=vision_status.state,
            frame_sequence=snapshot.frame_sequence,
            captured_at=snapshot.captured_at.isoformat(),
            face_present=snapshot.face_present,
            face_count=snapshot.face_count,
            head_pose=head_pose,
            eyes=eyes,
            mouth=mouth,
            selected_blendshapes=dict(snapshot.selected_blendshapes),
            quality=quality,
            error=vision_status.error,
        )
