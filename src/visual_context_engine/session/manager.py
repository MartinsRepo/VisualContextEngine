"""Session manager coordinating camera capture, vision inference, features, and temporal state."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from visual_context_engine.camera.capture import (
    CameraBackend,
    CameraCapture,
    CameraConfig,
    CameraState,
    CameraStatus,
)
from visual_context_engine.camera.frame_sampler import FrameSampler
from visual_context_engine.config import Settings
from visual_context_engine.features.face_features import (
    FaceFeatureExtractor,
    FaceFeatureSnapshot,
)
from visual_context_engine.temporal.analyzer import (
    TemporalAnalyzer,
    TemporalAnalyzerConfig,
    TemporalSummary,
)
from visual_context_engine.vision.face_landmarker import (
    FaceLandmarkerBackend,
    FaceLandmarkerConfig,
    FaceLandmarkerOutput,
    FaceLandmarkerWorker,
    VisionError,
    VisionState,
    VisionStatus,
)

logger = logging.getLogger(__name__)


class SessionError(RuntimeError):
    """Base exception for session lifecycle errors."""


class SessionAlreadyActiveError(SessionError):
    """Raised when attempting to create a session while another session is active."""


class SessionNotFoundError(SessionError):
    """Raised when referencing an unknown or already-closed session_id."""


class SessionState(StrEnum):
    """High-level service lifecycle states matching the system architecture."""

    STOPPED = "stopped"
    PAUSED = "paused"
    ACTIVE = "active"


class DataFreshnessStatus(StrEnum):
    """Explicit data freshness / error semantics for feature queries."""

    FRESH = "fresh"
    STALE = "stale"
    NO_SAMPLE = "no_sample"
    PAUSED = "paused"
    CAMERA_ERROR = "camera_error"
    VISION_ERROR = "vision_error"


@dataclass(frozen=True, slots=True)
class SessionInfo:
    """Snapshot of a single camera/analysis session."""

    session_id: str
    state: SessionState
    created_at: datetime
    camera: CameraStatus
    vision: VisionStatus


@dataclass(frozen=True, slots=True)
class FreshnessEvaluation:
    """Computed freshness/staleness state for latest feature or history queries."""

    status: DataFreshnessStatus
    is_fresh: bool
    sample_age_seconds: float | None
    stale_threshold_seconds: float
    error: str | None = None


def build_camera_config(settings: Settings) -> CameraConfig:
    """Build a CameraConfig from application settings."""
    return CameraConfig(
        device=settings.camera_device,
        width=settings.camera_width,
        height=settings.camera_height,
        fps=settings.camera_fps,
        use_v4l2=settings.camera_use_v4l2,
        max_consecutive_failures=settings.camera_max_consecutive_failures,
        read_failure_backoff_seconds=settings.camera_read_failure_backoff_seconds,
        stop_timeout_seconds=settings.camera_stop_timeout_seconds,
    )


def build_face_landmarker_config(settings: Settings) -> FaceLandmarkerConfig:
    """Build a FaceLandmarkerConfig from application settings."""
    return FaceLandmarkerConfig(
        model_path=settings.vision_model_path,
        model_sha256=settings.vision_model_sha256,
        num_faces=settings.vision_num_faces,
        min_face_detection_confidence=settings.vision_min_face_detection_confidence,
        min_face_presence_confidence=settings.vision_min_face_presence_confidence,
        min_tracking_confidence=settings.vision_min_tracking_confidence,
        output_face_blendshapes=settings.vision_output_blendshapes,
        output_facial_transformation_matrixes=settings.vision_output_transformation_matrix,
        max_consecutive_failures=settings.vision_max_consecutive_failures,
        poll_interval_seconds=settings.vision_poll_interval_seconds,
        stop_timeout_seconds=settings.vision_stop_timeout_seconds,
    )


def build_temporal_config(settings: Settings) -> TemporalAnalyzerConfig:
    """Build a TemporalAnalyzerConfig from application settings."""
    return TemporalAnalyzerConfig(
        window_seconds=settings.temporal_window_seconds,
        max_samples=settings.temporal_max_samples,
        max_events=settings.temporal_max_events,
        max_sample_gap_seconds=settings.temporal_max_sample_gap_seconds,
    )


class SessionManager:
    """Coordinates camera capture, frame sampling, vision, features, and temporal state.

    Enforces one active camera session at a time with explicit opaque `session_id`
    isolation and STOPPED / PAUSED / ACTIVE lifecycle boundaries:
    - STOPPED: camera closed, inference disabled, no active session.
    - PAUSED: camera running, inference disabled within an active session.
    - ACTIVE: camera running, Face Landmarker + feature extraction + temporal analysis active.
    """

    def __init__(
        self,
        settings: Settings,
        camera: CameraCapture | None = None,
        backend: CameraBackend | None = None,
        vision_worker: FaceLandmarkerWorker | None = None,
        vision_backend: FaceLandmarkerBackend | None = None,
        feature_extractor: FaceFeatureExtractor | None = None,
        temporal_analyzer: TemporalAnalyzer | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._lock = threading.Lock()
        self._features_lock = threading.Lock()
        self._default_camera_config = build_camera_config(settings)
        self._default_vision_config = build_face_landmarker_config(settings)

        self._feature_extractor = feature_extractor or FaceFeatureExtractor()
        self._temporal = temporal_analyzer or TemporalAnalyzer(
            config=build_temporal_config(settings)
        )
        self._latest_features: FaceFeatureSnapshot | None = None
        self._session_id: str | None = None
        self._session_created_at: datetime | None = None

        self._camera = camera or CameraCapture(
            config=self._default_camera_config,
            backend=backend,
            clock=clock,
        )
        self._frame_sampler = FrameSampler(
            source=self._camera,
            target_fps=settings.frame_sampler_target_fps,
            clock=clock,
        )
        self._vision = vision_worker or FaceLandmarkerWorker(
            frame_sampler=self._frame_sampler,
            config=self._default_vision_config,
            backend=vision_backend,
            on_result=self._handle_vision_result,
            clock=clock,
        )

    @property
    def camera(self) -> CameraCapture:
        """Return the underlying CameraCapture controller."""
        return self._camera

    @property
    def frame_sampler(self) -> FrameSampler:
        """Return the non-blocking FrameSampler."""
        return self._frame_sampler

    @property
    def vision(self) -> FaceLandmarkerWorker:
        """Return the FaceLandmarkerWorker controller."""
        return self._vision

    @property
    def feature_extractor(self) -> FaceFeatureExtractor:
        """Return the FaceFeatureExtractor instance."""
        return self._feature_extractor

    @property
    def temporal_analyzer(self) -> TemporalAnalyzer:
        """Return the session-scoped TemporalAnalyzer."""
        return self._temporal

    @property
    def active_session_id(self) -> str | None:
        """Return the current opaque session ID, or None when stopped."""
        with self._lock:
            return self._session_id

    def _handle_vision_result(self, output: FaceLandmarkerOutput) -> None:
        """Extract normalized features and ingest into the temporal window."""
        snapshot = self._feature_extractor.extract(output)
        with self._features_lock:
            self._latest_features = snapshot
        self._temporal.ingest(snapshot)

    def _clear_session_analysis_state(self) -> None:
        with self._features_lock:
            self._latest_features = None
        self._temporal.reset()

    def _build_camera_override(
        self,
        *,
        device: int | str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ) -> CameraConfig | None:
        if not any(value is not None for value in (device, width, height, fps)):
            return None
        base = self._default_camera_config
        return CameraConfig(
            device=base.device if device is None else device,
            width=base.width if width is None else width,
            height=base.height if height is None else height,
            fps=base.fps if fps is None else fps,
            use_v4l2=base.use_v4l2,
            max_consecutive_failures=base.max_consecutive_failures,
            read_failure_backoff_seconds=base.read_failure_backoff_seconds,
            stop_timeout_seconds=base.stop_timeout_seconds,
        )

    def _build_vision_override(
        self,
        *,
        model_path: str | None = None,
        num_faces: int | None = None,
        min_face_detection_confidence: float | None = None,
        min_face_presence_confidence: float | None = None,
        min_tracking_confidence: float | None = None,
        output_face_blendshapes: bool | None = None,
        output_facial_transformation_matrixes: bool | None = None,
    ) -> FaceLandmarkerConfig | None:
        overrides = (
            model_path,
            num_faces,
            min_face_detection_confidence,
            min_face_presence_confidence,
            min_tracking_confidence,
            output_face_blendshapes,
            output_facial_transformation_matrixes,
        )
        if not any(value is not None for value in overrides):
            return None
        base = self._default_vision_config
        return FaceLandmarkerConfig(
            model_path=base.model_path if model_path is None else model_path,
            model_sha256=base.model_sha256,
            num_faces=base.num_faces if num_faces is None else num_faces,
            min_face_detection_confidence=(
                base.min_face_detection_confidence
                if min_face_detection_confidence is None
                else min_face_detection_confidence
            ),
            min_face_presence_confidence=(
                base.min_face_presence_confidence
                if min_face_presence_confidence is None
                else min_face_presence_confidence
            ),
            min_tracking_confidence=(
                base.min_tracking_confidence
                if min_tracking_confidence is None
                else min_tracking_confidence
            ),
            output_face_blendshapes=(
                base.output_face_blendshapes
                if output_face_blendshapes is None
                else output_face_blendshapes
            ),
            output_facial_transformation_matrixes=(
                base.output_facial_transformation_matrixes
                if output_facial_transformation_matrixes is None
                else output_facial_transformation_matrixes
            ),
            max_consecutive_failures=base.max_consecutive_failures,
            poll_interval_seconds=base.poll_interval_seconds,
            stop_timeout_seconds=base.stop_timeout_seconds,
        )

    def _derive_state(
        self,
        cam_status: CameraStatus,
        vis_status: VisionStatus,
    ) -> SessionState:
        if cam_status.state != CameraState.RUNNING:
            return SessionState.STOPPED
        if vis_status.state == VisionState.RUNNING:
            return SessionState.ACTIVE
        return SessionState.PAUSED

    def get_service_state(self) -> SessionState:
        """Return the current aggregate STOPPED / PAUSED / ACTIVE state."""
        return self._derive_state(self._camera.status(), self._vision.status())

    def _require_session_unlocked(self, session_id: str) -> tuple[str, datetime]:
        if self._session_id is None or self._session_id != session_id:
            raise SessionNotFoundError(
                f"Session '{session_id}' does not exist or is no longer active."
            )
        created_at = self._session_created_at or datetime.now(UTC)
        return self._session_id, created_at

    def _build_session_info(self, session_id: str, created_at: datetime) -> SessionInfo:
        cam_status = self._camera.status()
        vis_status = self._vision.status()
        return SessionInfo(
            session_id=session_id,
            state=self._derive_state(cam_status, vis_status),
            created_at=created_at,
            camera=cam_status,
            vision=vis_status,
        )

    # ------------------------------------------------------------------
    # Versioned Session API (M6: /v1/sessions)
    # ------------------------------------------------------------------

    def create_session(
        self,
        *,
        device: int | str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        start_analysis: bool = False,
        model_path: str | None = None,
        num_faces: int | None = None,
        min_face_detection_confidence: float | None = None,
        min_face_presence_confidence: float | None = None,
        min_tracking_confidence: float | None = None,
        output_face_blendshapes: bool | None = None,
        output_facial_transformation_matrixes: bool | None = None,
    ) -> SessionInfo:
        """Open the camera, create a new isolated session_id, and optionally start analysis."""
        with self._lock:
            if self._session_id is not None and self._camera.status().state == CameraState.RUNNING:
                raise SessionAlreadyActiveError(
                    f"Session '{self._session_id}' is already active. "
                    "Stop it before starting a new session."
                )

            self._vision.stop()
            self._clear_session_analysis_state()
            self._frame_sampler.reset()

            cam_override = self._build_camera_override(
                device=device,
                width=width,
                height=height,
                fps=fps,
            )
            self._camera.start(config=cam_override)

            session_id = f"sess_{uuid.uuid4().hex}"
            created_at = datetime.now(UTC)
            self._session_id = session_id
            self._session_created_at = created_at

            if start_analysis:
                vis_override = self._build_vision_override(
                    model_path=model_path,
                    num_faces=num_faces,
                    min_face_detection_confidence=min_face_detection_confidence,
                    min_face_presence_confidence=min_face_presence_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                    output_face_blendshapes=output_face_blendshapes,
                    output_facial_transformation_matrixes=output_facial_transformation_matrixes,
                )
                try:
                    self._vision.start(config=vis_override)
                except Exception:
                    # Roll back camera & session cleanly on vision startup error
                    self._camera.stop()
                    self._clear_session_analysis_state()
                    self._session_id = None
                    self._session_created_at = None
                    raise

            logger.info(
                "Created session %s (start_analysis=%s, state=%s)",
                session_id,
                start_analysis,
                self.get_service_state(),
            )
            return self._build_session_info(session_id, created_at)

    def get_active_session(self) -> SessionInfo | None:
        """Return the currently active SessionInfo, or None if stopped."""
        with self._lock:
            if self._session_id is None:
                return None
            created_at = self._session_created_at or datetime.now(UTC)
            return self._build_session_info(self._session_id, created_at)

    def get_session(self, session_id: str) -> SessionInfo:
        """Return the current state of an active session by ID."""
        with self._lock:
            sid, created_at = self._require_session_unlocked(session_id)
            return self._build_session_info(sid, created_at)

    def set_session_analysis(
        self,
        session_id: str,
        *,
        enabled: bool,
        model_path: str | None = None,
        num_faces: int | None = None,
        min_face_detection_confidence: float | None = None,
        min_face_presence_confidence: float | None = None,
        min_tracking_confidence: float | None = None,
        output_face_blendshapes: bool | None = None,
        output_facial_transformation_matrixes: bool | None = None,
    ) -> SessionInfo:
        """Enable (resume) or pause MediaPipe inference without changing session_id."""
        with self._lock:
            sid, created_at = self._require_session_unlocked(session_id)
            if enabled:
                if self._camera.status().state != CameraState.RUNNING:
                    raise VisionError(
                        "Cannot enable analysis because camera capture is not running."
                    )
                vis_override = self._build_vision_override(
                    model_path=model_path,
                    num_faces=num_faces,
                    min_face_detection_confidence=min_face_detection_confidence,
                    min_face_presence_confidence=min_face_presence_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                    output_face_blendshapes=output_face_blendshapes,
                    output_facial_transformation_matrixes=output_facial_transformation_matrixes,
                )
                if self._vision.status().state != VisionState.RUNNING:
                    self._frame_sampler.reset()
                    self._temporal.abort_pending_transitions()
                self._vision.start(config=vis_override)
            else:
                self._vision.stop()
                self._temporal.abort_pending_transitions()

            return self._build_session_info(sid, created_at)

    def delete_session(self, session_id: str) -> SessionInfo:
        """Stop inference and camera, clear session temporal state, and invalidate session_id."""
        with self._lock:
            sid, created_at = self._require_session_unlocked(session_id)
            self._vision.stop()
            self._clear_session_analysis_state()
            self._camera.stop()
            self._frame_sampler.reset()
            self._session_id = None
            self._session_created_at = None
            logger.info("Closed and invalidated session %s", sid)
            return self._build_session_info(sid, created_at)

    def evaluate_freshness(
        self,
        snapshot: FaceFeatureSnapshot | None,
        *,
        cam_status: CameraStatus | None = None,
        vis_status: VisionStatus | None = None,
    ) -> FreshnessEvaluation:
        """Evaluate explicit freshness/staleness semantics for the current pipeline state."""
        cam = cam_status or self._camera.status()
        vis = vis_status or self._vision.status()
        threshold = self._settings.api_stale_sample_seconds

        sample_age: float | None = None
        if snapshot is not None:
            sample_age = round(max(0.0, self._clock() - snapshot.monotonic_ts), 3)

        if cam.state == CameraState.ERROR:
            return FreshnessEvaluation(
                status=DataFreshnessStatus.CAMERA_ERROR,
                is_fresh=False,
                sample_age_seconds=sample_age,
                stale_threshold_seconds=threshold,
                error=cam.error,
            )
        if vis.state == VisionState.ERROR:
            return FreshnessEvaluation(
                status=DataFreshnessStatus.VISION_ERROR,
                is_fresh=False,
                sample_age_seconds=sample_age,
                stale_threshold_seconds=threshold,
                error=vis.error,
            )
        if vis.state != VisionState.RUNNING:
            return FreshnessEvaluation(
                status=DataFreshnessStatus.PAUSED,
                is_fresh=False,
                sample_age_seconds=sample_age,
                stale_threshold_seconds=threshold,
                error=None,
            )
        if snapshot is None or sample_age is None:
            return FreshnessEvaluation(
                status=DataFreshnessStatus.NO_SAMPLE,
                is_fresh=False,
                sample_age_seconds=None,
                stale_threshold_seconds=threshold,
                error=None,
            )
        if sample_age > threshold:
            return FreshnessEvaluation(
                status=DataFreshnessStatus.STALE,
                is_fresh=False,
                sample_age_seconds=sample_age,
                stale_threshold_seconds=threshold,
                error=None,
            )
        return FreshnessEvaluation(
            status=DataFreshnessStatus.FRESH,
            is_fresh=True,
            sample_age_seconds=sample_age,
            stale_threshold_seconds=threshold,
            error=None,
        )

    def get_session_latest_features(
        self,
        session_id: str,
    ) -> tuple[SessionInfo, FaceFeatureSnapshot | None, FreshnessEvaluation]:
        """Return session info, latest feature snapshot, and explicit freshness evaluation."""
        info = self.get_session(session_id)
        snapshot = self.get_latest_features()
        freshness = self.evaluate_freshness(
            snapshot,
            cam_status=info.camera,
            vis_status=info.vision,
        )
        return info, snapshot, freshness

    def get_session_features_history(
        self,
        session_id: str,
        *,
        window_seconds: float | None = None,
        max_events: int = 50,
    ) -> tuple[SessionInfo, TemporalSummary, FreshnessEvaluation]:
        """Return session info, bounded temporal summary, and freshness evaluation."""
        info = self.get_session(session_id)
        summary = self._temporal.summarize(
            window_seconds=window_seconds,
            max_events=max_events,
        )
        snapshot = self.get_latest_features()
        freshness = self.evaluate_freshness(
            snapshot,
            cam_status=info.camera,
            vis_status=info.vision,
        )
        return info, summary, freshness

    # ------------------------------------------------------------------
    # Direct M2–M5 control helpers (kept for backwards compatibility)
    # ------------------------------------------------------------------

    def start_camera(
        self,
        *,
        device: int | str | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
    ) -> CameraStatus:
        """Start camera capture with default or overridden camera parameters."""
        with self._lock:
            config_override = self._build_camera_override(
                device=device,
                width=width,
                height=height,
                fps=fps,
            )
            was_running = self._camera.status().state == CameraState.RUNNING
            if not was_running:
                self._frame_sampler.reset()
            status = self._camera.start(config=config_override)
            if self._session_id is None and status.state == CameraState.RUNNING:
                self._session_id = f"sess_{uuid.uuid4().hex}"
                self._session_created_at = datetime.now(UTC)
            return status

    def stop_camera(self) -> CameraStatus:
        """Stop vision inference (if running), stop camera capture, and release hardware."""
        with self._lock:
            self._vision.stop()
            self._clear_session_analysis_state()
            status = self._camera.stop()
            self._frame_sampler.reset()
            self._session_id = None
            self._session_created_at = None
            return status

    def get_camera_status(self) -> CameraStatus:
        """Return the current structured camera telemetry snapshot."""
        return self._camera.status()

    def start_vision(
        self,
        *,
        model_path: str | None = None,
        num_faces: int | None = None,
        min_face_detection_confidence: float | None = None,
        min_face_presence_confidence: float | None = None,
        min_tracking_confidence: float | None = None,
        output_face_blendshapes: bool | None = None,
        output_facial_transformation_matrixes: bool | None = None,
    ) -> VisionStatus:
        """Start Face Landmarker inference on the active camera stream."""
        with self._lock:
            if self._camera.status().state != CameraState.RUNNING:
                raise VisionError(
                    "Camera must be running before starting Face Landmarker inference."
                )

            config_override = self._build_vision_override(
                model_path=model_path,
                num_faces=num_faces,
                min_face_detection_confidence=min_face_detection_confidence,
                min_face_presence_confidence=min_face_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
                output_face_blendshapes=output_face_blendshapes,
                output_facial_transformation_matrixes=output_facial_transformation_matrixes,
            )

            if self._vision.status().state != VisionState.RUNNING:
                self._frame_sampler.reset()
                self._clear_session_analysis_state()
            return self._vision.start(config=config_override)

    def stop_vision(self) -> VisionStatus:
        """Stop Face Landmarker inference while keeping camera capture running (PAUSED)."""
        with self._lock:
            status = self._vision.stop()
            self._clear_session_analysis_state()
            return status

    def get_vision_status(self) -> VisionStatus:
        """Return the current structured vision inference telemetry."""
        return self._vision.status()

    def get_latest_vision_result(self) -> FaceLandmarkerOutput | None:
        """Return the latest structured Face Landmarker output, if available."""
        return self._vision.get_latest_result()

    def get_latest_features(self) -> FaceFeatureSnapshot | None:
        """Return the latest normalized FaceFeatureSnapshot, if available."""
        with self._features_lock:
            cached = self._latest_features
        if cached is not None:
            return cached
        raw = self._vision.get_latest_result()
        if raw is None:
            return None
        return self._feature_extractor.extract(raw)

    def get_temporal_summary(
        self,
        *,
        window_seconds: float | None = None,
        max_events: int = 50,
    ) -> TemporalSummary:
        """Return a bounded temporal summary and transition events for the active session."""
        return self._temporal.summarize(
            window_seconds=window_seconds,
            max_events=max_events,
        )

    def shutdown(self) -> None:
        """Cleanly release vision and camera resources on application shutdown."""
        logger.info("Shutting down SessionManager and releasing vision and camera resources")
        self.stop_camera()
