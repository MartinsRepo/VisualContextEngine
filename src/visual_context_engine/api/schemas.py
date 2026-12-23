"""Pydantic API schemas (structured JSON telemetry only; never raw video frames)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from visual_context_engine.camera.capture import CameraState, CameraStatus
from visual_context_engine.features.face_features import (
    FEATURE_SCHEMA_VERSION,
    FaceFeatureSnapshot,
)
from visual_context_engine.session.manager import (
    DataFreshnessStatus,
    FreshnessEvaluation,
    SessionInfo,
    SessionState,
)
from visual_context_engine.temporal.analyzer import TemporalSummary
from visual_context_engine.temporal.event_detector import TemporalEventType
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


class TemporalEventSchema(BaseModel):
    """Discrete transition-based temporal event."""

    event_type: TemporalEventType
    start_timestamp: str
    end_timestamp: str
    duration_ms: float
    start_sequence: int
    end_sequence: int
    peak_value: float
    confidence: float


class HeadMotionSummarySchema(BaseModel):
    """Windowed geometric head-pose summary."""

    sample_count: int
    mean_yaw_deg: float | None = None
    mean_pitch_deg: float | None = None
    mean_roll_deg: float | None = None
    yaw_range_deg: float | None = None
    pitch_range_deg: float | None = None
    roll_range_deg: float | None = None
    yaw_delta_deg: float | None = None
    pitch_delta_deg: float | None = None
    roll_delta_deg: float | None = None
    mean_angular_speed_deg_per_sec: float | None = None
    frontal_ratio: float | None = None


class EyeTemporalSummarySchema(BaseModel):
    """Windowed eye aperture, transition blink count/rate, and dominant gaze."""

    sample_count: int
    mean_aperture: float | None = None
    eyes_closed_ratio: float | None = None
    blink_count: int = 0
    blink_rate_per_min: float | None = None
    dominant_gaze_direction: str | None = None


class MouthMovementSummarySchema(BaseModel):
    """Windowed mouth-movement summary and transition event count."""

    sample_count: int
    mean_aperture: float | None = None
    max_aperture: float | None = None
    aperture_range: float | None = None
    mean_jaw_open_score: float | None = None
    mouth_open_ratio: float | None = None
    mouth_open_event_count: int = 0


class FeaturesHistoryResponse(BaseModel):
    """Bounded time-window temporal summary and transition events (no raw images/landmarks)."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    available: bool
    service_state: SessionState
    vision_state: VisionState
    window_seconds: float
    observed_span_seconds: float
    sample_count: int
    face_present_samples: int
    missing_face_samples: int
    face_present_ratio: float
    timestamp_gap_count: int
    oldest_captured_at: str | None = None
    latest_captured_at: str | None = None
    head_motion: HeadMotionSummarySchema
    eye_summary: EyeTemporalSummarySchema
    mouth_movement: MouthMovementSummarySchema
    recent_events: list[TemporalEventSchema] = Field(default_factory=list)
    error: str | None = None

    @classmethod
    def from_summary(
        cls,
        summary: TemporalSummary,
        *,
        service_state: SessionState,
        vision_status: VisionStatus,
    ) -> FeaturesHistoryResponse:
        return cls(
            schema_version=summary.schema_version,
            available=summary.sample_count > 0,
            service_state=service_state,
            vision_state=vision_status.state,
            window_seconds=summary.window_seconds,
            observed_span_seconds=summary.observed_span_seconds,
            sample_count=summary.sample_count,
            face_present_samples=summary.face_present_samples,
            missing_face_samples=summary.missing_face_samples,
            face_present_ratio=summary.face_present_ratio,
            timestamp_gap_count=summary.timestamp_gap_count,
            oldest_captured_at=(
                summary.oldest_captured_at.isoformat()
                if summary.oldest_captured_at is not None
                else None
            ),
            latest_captured_at=(
                summary.latest_captured_at.isoformat()
                if summary.latest_captured_at is not None
                else None
            ),
            head_motion=HeadMotionSummarySchema(
                sample_count=summary.head_motion.sample_count,
                mean_yaw_deg=summary.head_motion.mean_yaw_deg,
                mean_pitch_deg=summary.head_motion.mean_pitch_deg,
                mean_roll_deg=summary.head_motion.mean_roll_deg,
                yaw_range_deg=summary.head_motion.yaw_range_deg,
                pitch_range_deg=summary.head_motion.pitch_range_deg,
                roll_range_deg=summary.head_motion.roll_range_deg,
                yaw_delta_deg=summary.head_motion.yaw_delta_deg,
                pitch_delta_deg=summary.head_motion.pitch_delta_deg,
                roll_delta_deg=summary.head_motion.roll_delta_deg,
                mean_angular_speed_deg_per_sec=summary.head_motion.mean_angular_speed_deg_per_sec,
                frontal_ratio=summary.head_motion.frontal_ratio,
            ),
            eye_summary=EyeTemporalSummarySchema(
                sample_count=summary.eye_summary.sample_count,
                mean_aperture=summary.eye_summary.mean_aperture,
                eyes_closed_ratio=summary.eye_summary.eyes_closed_ratio,
                blink_count=summary.eye_summary.blink_count,
                blink_rate_per_min=summary.eye_summary.blink_rate_per_min,
                dominant_gaze_direction=summary.eye_summary.dominant_gaze_direction,
            ),
            mouth_movement=MouthMovementSummarySchema(
                sample_count=summary.mouth_movement.sample_count,
                mean_aperture=summary.mouth_movement.mean_aperture,
                max_aperture=summary.mouth_movement.max_aperture,
                aperture_range=summary.mouth_movement.aperture_range,
                mean_jaw_open_score=summary.mouth_movement.mean_jaw_open_score,
                mouth_open_ratio=summary.mouth_movement.mouth_open_ratio,
                mouth_open_event_count=summary.mouth_movement.mouth_open_event_count,
            ),
            recent_events=[
                TemporalEventSchema(
                    event_type=ev.event_type,
                    start_timestamp=ev.start_timestamp.isoformat(),
                    end_timestamp=ev.end_timestamp.isoformat(),
                    duration_ms=ev.duration_ms,
                    start_sequence=ev.start_sequence,
                    end_sequence=ev.end_sequence,
                    peak_value=ev.peak_value,
                    confidence=ev.confidence,
                )
                for ev in summary.recent_events
            ],
            error=vision_status.error,
        )


# ----------------------------------------------------------------------
# Versioned /v1 Session, Freshness & API Error Schemas (M6)
# ----------------------------------------------------------------------


class ApiErrorDetail(BaseModel):
    """Machine-readable error code and human-readable message."""

    code: str
    message: str
    details: dict[str, Any] | list[Any] | None = None


class ApiErrorResponse(BaseModel):
    """Consistent JSON error envelope for /v1 API errors."""

    error: ApiErrorDetail


class SessionCreateRequest(BaseModel):
    """Request body for POST /v1/sessions."""

    device: int | str | None = Field(
        default=None,
        description="Optional camera index (e.g. 0) or V4L2 device path (e.g. /dev/video0).",
    )
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)
    fps: float | None = Field(default=None, gt=0)
    start_analysis: bool = Field(
        default=False,
        description="If true, immediately start MediaPipe analysis (ACTIVE); otherwise PAUSED.",
    )
    model_path: str | None = Field(default=None, min_length=1)
    num_faces: int | None = Field(default=None, ge=1, le=5)
    output_face_blendshapes: bool | None = None
    output_facial_transformation_matrixes: bool | None = None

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


class SessionAnalysisRequest(BaseModel):
    """Request body for POST /v1/sessions/{session_id}/analysis."""

    enabled: bool = Field(description="True to enable/resume inference, False to pause inference.")
    model_path: str | None = Field(default=None, min_length=1)
    num_faces: int | None = Field(default=None, ge=1, le=5)
    min_face_detection_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    min_face_presence_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    min_tracking_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    output_face_blendshapes: bool | None = None
    output_facial_transformation_matrixes: bool | None = None


class SessionResponse(BaseModel):
    """Versioned session state including camera and analysis telemetry (no raw images)."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    session_id: str
    state: SessionState
    created_at: str
    camera: CameraStatusResponse
    vision: VisionStatusResponse

    @classmethod
    def from_session_info(cls, info: SessionInfo) -> SessionResponse:
        return cls(
            schema_version=FEATURE_SCHEMA_VERSION,
            session_id=info.session_id,
            state=info.state,
            created_at=info.created_at.isoformat(),
            camera=CameraStatusResponse.from_camera_status(info.camera),
            vision=VisionStatusResponse.from_vision_status(
                info.vision,
                service_state=info.state,
            ),
        )


class ActiveSessionResponse(BaseModel):
    """Response for GET /v1/sessions indicating the active session, if any."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    active_session: SessionResponse | None = None


class SessionDeleteResponse(BaseModel):
    """Confirmation payload for DELETE /v1/sessions/{session_id}."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    session_id: str
    state: SessionState
    closed: bool = True


class SessionFeaturesLatestResponse(BaseModel):
    """Versioned latest feature snapshot with session isolation and freshness semantics."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    session_id: str
    analysis_state: SessionState
    freshness_status: DataFreshnessStatus
    is_fresh: bool
    sample_age_seconds: float | None = None
    stale_threshold_seconds: float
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
    def from_session_snapshot(
        cls,
        info: SessionInfo,
        snapshot: FaceFeatureSnapshot | None,
        freshness: FreshnessEvaluation,
    ) -> SessionFeaturesLatestResponse:
        base = FeaturesLatestResponse.from_snapshot(
            snapshot,
            service_state=info.state,
            vision_status=info.vision,
        )
        return cls(
            schema_version=base.schema_version,
            session_id=info.session_id,
            analysis_state=info.state,
            freshness_status=freshness.status,
            is_fresh=freshness.is_fresh,
            sample_age_seconds=freshness.sample_age_seconds,
            stale_threshold_seconds=freshness.stale_threshold_seconds,
            frame_sequence=base.frame_sequence,
            captured_at=base.captured_at,
            face_present=base.face_present,
            face_count=base.face_count,
            head_pose=base.head_pose,
            eyes=base.eyes,
            mouth=base.mouth,
            selected_blendshapes=base.selected_blendshapes,
            quality=base.quality,
            error=freshness.error or base.error,
        )


class SessionFeaturesHistoryResponse(BaseModel):
    """Versioned bounded time-window history & transition events tied to a session_id."""

    schema_version: str = FEATURE_SCHEMA_VERSION
    session_id: str
    analysis_state: SessionState
    freshness_status: DataFreshnessStatus
    is_fresh: bool
    sample_age_seconds: float | None = None
    stale_threshold_seconds: float
    window_seconds: float
    observed_span_seconds: float
    sample_count: int
    face_present_samples: int
    missing_face_samples: int
    face_present_ratio: float
    timestamp_gap_count: int
    oldest_captured_at: str | None = None
    latest_captured_at: str | None = None
    head_motion: HeadMotionSummarySchema
    eye_summary: EyeTemporalSummarySchema
    mouth_movement: MouthMovementSummarySchema
    recent_events: list[TemporalEventSchema] = Field(default_factory=list)
    error: str | None = None

    @classmethod
    def from_session_summary(
        cls,
        info: SessionInfo,
        summary: TemporalSummary,
        freshness: FreshnessEvaluation,
    ) -> SessionFeaturesHistoryResponse:
        base = FeaturesHistoryResponse.from_summary(
            summary,
            service_state=info.state,
            vision_status=info.vision,
        )
        return cls(
            schema_version=base.schema_version,
            session_id=info.session_id,
            analysis_state=info.state,
            freshness_status=freshness.status,
            is_fresh=freshness.is_fresh,
            sample_age_seconds=freshness.sample_age_seconds,
            stale_threshold_seconds=freshness.stale_threshold_seconds,
            window_seconds=base.window_seconds,
            observed_span_seconds=base.observed_span_seconds,
            sample_count=base.sample_count,
            face_present_samples=base.face_present_samples,
            missing_face_samples=base.missing_face_samples,
            face_present_ratio=base.face_present_ratio,
            timestamp_gap_count=base.timestamp_gap_count,
            oldest_captured_at=base.oldest_captured_at,
            latest_captured_at=base.latest_captured_at,
            head_motion=base.head_motion,
            eye_summary=base.eye_summary,
            mouth_movement=base.mouth_movement,
            recent_events=base.recent_events,
            error=freshness.error or base.error,
        )
