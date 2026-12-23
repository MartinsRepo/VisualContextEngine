"""MediaPipe Tasks Face Landmarker backend and dedicated inference worker (M3)."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from visual_context_engine.camera.capture import CapturedFrame
from visual_context_engine.camera.frame_sampler import FrameSampler

logger = logging.getLogger(__name__)


class VisionError(RuntimeError):
    """Base exception for vision inference errors."""


class ModelInitializationError(VisionError):
    """Raised when the MediaPipe Face Landmarker model cannot be verified or loaded."""


class InferenceError(VisionError):
    """Raised when MediaPipe Face Landmarker inference fails on a frame."""


class VisionState(StrEnum):
    """Lifecycle states for the Face Landmarker inference worker."""

    STOPPED = "stopped"
    RUNNING = "running"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class FaceLandmarkerConfig:
    """Configuration for MediaPipe Tasks Face Landmarker."""

    model_path: str = "models/face_landmarker.task"
    model_sha256: str | None = None
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    output_face_blendshapes: bool = True
    output_facial_transformation_matrixes: bool = True
    max_consecutive_failures: int = 10
    poll_interval_seconds: float = 0.01
    stop_timeout_seconds: float = 2.0

    def __post_init__(self) -> None:
        if not self.model_path.strip():
            raise ValueError("model_path must not be empty")
        if self.num_faces < 1:
            raise ValueError("num_faces must be at least 1")
        for field_name, value in (
            ("min_face_detection_confidence", self.min_face_detection_confidence),
            ("min_face_presence_confidence", self.min_face_presence_confidence),
            ("min_tracking_confidence", self.min_tracking_confidence),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be between 0.0 and 1.0")
        if self.max_consecutive_failures <= 0:
            raise ValueError("max_consecutive_failures must be positive")
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        if self.stop_timeout_seconds <= 0:
            raise ValueError("stop_timeout_seconds must be positive")


@dataclass(frozen=True, slots=True)
class NormalizedLandmarkPoint:
    """Normalized 3D facial landmark point in image coordinates."""

    x: float
    y: float
    z: float
    visibility: float | None = None
    presence: float | None = None


@dataclass(frozen=True, slots=True)
class DetectionData:
    """Normalized output extracted from a single Face Landmarker detection call.

    Landmark count is treated dynamically (for example 468 or 478 points depending
    on the model configuration) and never hard-coded.
    """

    face_present: bool
    face_count: int
    landmarks: tuple[NormalizedLandmarkPoint, ...] = ()
    blendshapes: dict[str, float] = field(default_factory=dict)
    transformation_matrix: tuple[tuple[float, ...], ...] | None = None

    @property
    def landmark_count(self) -> int:
        return len(self.landmarks)


@dataclass(frozen=True, slots=True)
class FaceLandmarkerOutput:
    """Structured inference result for a single sampled frame (never contains raw images)."""

    frame_sequence: int
    captured_at: datetime
    monotonic_ts: float
    processed_at: datetime
    inference_time_ms: float
    face_present: bool
    face_count: int
    landmark_count: int
    landmarks: tuple[NormalizedLandmarkPoint, ...] = ()
    blendshapes: dict[str, float] = field(default_factory=dict)
    transformation_matrix: tuple[tuple[float, ...], ...] | None = None


@dataclass(frozen=True, slots=True)
class VisionStatus:
    """Structured operational telemetry for the Face Landmarker worker."""

    state: VisionState
    model_path: str
    processed_frames: int
    faces_detected_frames: int
    no_face_frames: int
    inference_errors: int
    inference_fps: float
    last_inference_ms: float | None
    last_frame_sequence: int | None
    last_frame_timestamp: datetime | None
    face_present: bool | None
    landmark_count: int
    has_blendshapes: bool
    has_transformation_matrix: bool
    started_at: datetime | None
    error: str | None


class FaceLandmarkerHandle(Protocol):
    """Minimal protocol wrapping MediaPipe FaceLandmarker for production and test doubles."""

    def detect_for_video(self, frame_bgr: Any, timestamp_ms: int) -> DetectionData: ...

    def close(self) -> None: ...


class FaceLandmarkerBackend(Protocol):
    """Factory protocol creating an initialized FaceLandmarkerHandle."""

    def create(self, config: FaceLandmarkerConfig) -> FaceLandmarkerHandle: ...


def compute_file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_model_file(model_path: str | Path, expected_sha256: str | None = None) -> Path:
    """Validate that the local MediaPipe model asset exists and matches optional SHA-256."""
    path = Path(model_path)
    if not path.exists() or not path.is_file():
        raise ModelInitializationError(
            f"Face Landmarker model file not found at '{path}'. "
            "Run 'python scripts/download_models.py' or set VCE_VISION_MODEL_PATH."
        )
    if path.stat().st_size == 0:
        raise ModelInitializationError(f"Face Landmarker model file '{path}' is empty.")

    if expected_sha256:
        actual = compute_file_sha256(path)
        expected = expected_sha256.strip().lower()
        if actual != expected:
            raise ModelInitializationError(
                f"Face Landmarker model SHA-256 mismatch for '{path}': "
                f"expected {expected}, got {actual}."
            )
    return path


def parse_mediapipe_result(mp_result: Any) -> DetectionData:
    """Convert a MediaPipe FaceLandmarkerResult object into clean Python data types.

    Extracts the primary face (index 0) landmarks, optional blendshape scores,
    and optional 4x4 facial transformation matrix without assuming a fixed
    landmark count.
    """
    raw_faces = getattr(mp_result, "face_landmarks", None) or []
    face_count = len(raw_faces)
    if face_count == 0:
        return DetectionData(face_present=False, face_count=0)

    primary_landmarks = tuple(
        NormalizedLandmarkPoint(
            x=float(lm.x),
            y=float(lm.y),
            z=float(lm.z),
            visibility=(
                float(lm.visibility) if getattr(lm, "visibility", None) is not None else None
            ),
            presence=(float(lm.presence) if getattr(lm, "presence", None) is not None else None),
        )
        for lm in raw_faces[0]
    )

    blendshapes: dict[str, float] = {}
    raw_blendshapes = getattr(mp_result, "face_blendshapes", None) or []
    if raw_blendshapes:
        for category in raw_blendshapes[0]:
            name = getattr(category, "category_name", None) or str(
                getattr(category, "index", "unknown")
            )
            blendshapes[str(name)] = round(float(category.score), 6)

    transformation_matrix: tuple[tuple[float, ...], ...] | None = None
    raw_matrices = getattr(mp_result, "facial_transformation_matrixes", None) or []
    if raw_matrices:
        matrix_arr = np.asarray(raw_matrices[0], dtype=float)
        if matrix_arr.ndim == 2:
            transformation_matrix = tuple(
                tuple(round(float(val), 6) for val in row) for row in matrix_arr
            )

    return DetectionData(
        face_present=True,
        face_count=face_count,
        landmarks=primary_landmarks,
        blendshapes=blendshapes,
        transformation_matrix=transformation_matrix,
    )


def _bgr_frame_to_rgb(frame_bgr: Any) -> np.ndarray:
    """Convert a 3-channel OpenCV BGR frame to a contiguous uint8 RGB array."""
    arr = np.asarray(frame_bgr)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise InferenceError(f"Expected HxWx3 BGR frame array, got shape {arr.shape!r}")
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8, copy=False)
    # Reverse channel order BGR -> RGB and ensure C-contiguous memory for MediaPipe Image
    return np.ascontiguousarray(arr[:, :, 2::-1])


class _MediaPipeFaceLandmarkerHandle:
    """Concrete handle wrapping mediapipe.tasks.python.vision.FaceLandmarker."""

    def __init__(self, landmarker: Any, mp_module: Any) -> None:
        self._landmarker = landmarker
        self._mp = mp_module

    def detect_for_video(self, frame_bgr: Any, timestamp_ms: int) -> DetectionData:
        rgb_frame = _bgr_frame_to_rgb(frame_bgr)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
        try:
            mp_result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as exc:
            raise InferenceError(f"MediaPipe FaceLandmarker inference failed: {exc}") from exc
        return parse_mediapipe_result(mp_result)

    def close(self) -> None:
        self._landmarker.close()


class MediaPipeFaceLandmarkerBackend:
    """Creates MediaPipe Tasks FaceLandmarker instances in VIDEO running mode."""

    def create(self, config: FaceLandmarkerConfig) -> FaceLandmarkerHandle:
        model_path = verify_model_file(config.model_path, expected_sha256=config.model_sha256)

        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            raise ModelInitializationError(
                "MediaPipe is not installed; install mediapipe>=0.10.14"
            ) from exc

        try:
            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.VIDEO,
                num_faces=config.num_faces,
                min_face_detection_confidence=config.min_face_detection_confidence,
                min_face_presence_confidence=config.min_face_presence_confidence,
                min_tracking_confidence=config.min_tracking_confidence,
                output_face_blendshapes=config.output_face_blendshapes,
                output_facial_transformation_matrixes=config.output_facial_transformation_matrixes,
            )
            landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            raise ModelInitializationError(
                f"Failed to initialize MediaPipe FaceLandmarker from '{model_path}': {exc}"
            ) from exc

        logger.info(
            "Initialized MediaPipe FaceLandmarker (model=%s, num_faces=%d, "
            "blendshapes=%s, matrix=%s)",
            model_path,
            config.num_faces,
            config.output_face_blendshapes,
            config.output_facial_transformation_matrixes,
        )
        return _MediaPipeFaceLandmarkerHandle(landmarker=landmarker, mp_module=mp)


class FaceLandmarkerWorker:
    """Dedicated background worker running Face Landmarker on sampled camera frames."""

    def __init__(
        self,
        frame_sampler: FrameSampler,
        config: FaceLandmarkerConfig | None = None,
        backend: FaceLandmarkerBackend | None = None,
        on_result: Callable[[FaceLandmarkerOutput], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sampler = frame_sampler
        self._config = config or FaceLandmarkerConfig()
        self._backend: FaceLandmarkerBackend = backend or MediaPipeFaceLandmarkerBackend()
        self._on_result = on_result
        self._clock = clock

        self._lifecycle_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._handle_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._handle: FaceLandmarkerHandle | None = None

        self._state: VisionState = VisionState.STOPPED
        self._processed_frames: int = 0
        self._faces_detected_frames: int = 0
        self._no_face_frames: int = 0
        self._inference_errors: int = 0
        self._inference_timestamps: deque[float] = deque(maxlen=30)
        self._last_inference_ms: float | None = None
        self._latest_output: FaceLandmarkerOutput | None = None
        self._started_at: datetime | None = None
        self._error: str | None = None

    @property
    def config(self) -> FaceLandmarkerConfig:
        """Return the active Face Landmarker configuration."""
        with self._stats_lock:
            return self._config

    def start(self, config: FaceLandmarkerConfig | None = None) -> VisionStatus:
        """Initialize the Face Landmarker model and start the background inference thread."""
        with self._lifecycle_lock:
            if (
                self._state == VisionState.RUNNING
                and self._thread is not None
                and self._thread.is_alive()
            ):
                logger.info("FaceLandmarkerWorker is already running")
                return self.status()

            self._cleanup_worker_unlocked()

            active_config = config or self._config
            with self._stats_lock:
                self._config = active_config

            try:
                handle = self._backend.create(active_config)
            except ModelInitializationError as exc:
                self._record_init_error(str(exc))
                raise
            except Exception as exc:
                msg = f"Unexpected error initializing FaceLandmarker: {exc}"
                self._record_init_error(msg)
                raise ModelInitializationError(msg) from exc

            self._stop_event = threading.Event()
            with self._handle_lock:
                self._handle = handle

            started_at = datetime.now(UTC)
            with self._stats_lock:
                self._state = VisionState.RUNNING
                self._processed_frames = 0
                self._faces_detected_frames = 0
                self._no_face_frames = 0
                self._inference_errors = 0
                self._inference_timestamps.clear()
                self._last_inference_ms = None
                self._latest_output = None
                self._started_at = started_at
                self._error = None

            worker = threading.Thread(
                target=self._inference_loop,
                args=(handle, active_config, self._stop_event),
                name="vce-face-landmarker",
                daemon=True,
            )
            self._thread = worker
            worker.start()

            logger.info("Started FaceLandmarker inference thread")
            return self.status()

    def stop(self) -> VisionStatus:
        """Stop background inference, release MediaPipe resources, and clear latest result."""
        with self._lifecycle_lock:
            self._cleanup_worker_unlocked()
            with self._stats_lock:
                self._state = VisionState.STOPPED
                self._error = None
                self._inference_timestamps.clear()
                self._latest_output = None
                self._started_at = None

            logger.info("Stopped FaceLandmarker inference thread")
            return self.status()

    def get_latest_result(self) -> FaceLandmarkerOutput | None:
        """Return the latest structured Face Landmarker result without blocking inference."""
        with self._stats_lock:
            return self._latest_output

    def status(self) -> VisionStatus:
        """Return a thread-safe structured telemetry snapshot."""
        with self._stats_lock:
            latest = self._latest_output
            return VisionStatus(
                state=self._state,
                model_path=self._config.model_path,
                processed_frames=self._processed_frames,
                faces_detected_frames=self._faces_detected_frames,
                no_face_frames=self._no_face_frames,
                inference_errors=self._inference_errors,
                inference_fps=self._compute_fps_unlocked(),
                last_inference_ms=self._last_inference_ms,
                last_frame_sequence=latest.frame_sequence if latest is not None else None,
                last_frame_timestamp=latest.captured_at if latest is not None else None,
                face_present=latest.face_present if latest is not None else None,
                landmark_count=latest.landmark_count if latest is not None else 0,
                has_blendshapes=bool(latest.blendshapes) if latest is not None else False,
                has_transformation_matrix=(
                    latest.transformation_matrix is not None if latest is not None else False
                ),
                started_at=self._started_at,
                error=self._error,
            )

    def _record_init_error(self, message: str) -> None:
        logger.error("FaceLandmarker initialization failed: %s", message)
        with self._stats_lock:
            self._state = VisionState.ERROR
            self._processed_frames = 0
            self._faces_detected_frames = 0
            self._no_face_frames = 0
            self._inference_errors = 0
            self._inference_timestamps.clear()
            self._last_inference_ms = None
            self._latest_output = None
            self._started_at = None
            self._error = message

    def _cleanup_worker_unlocked(self) -> None:
        """Stop the active inference thread and close any open handle.

        Caller must hold `_lifecycle_lock`.
        """
        self._stop_event.set()
        thread = self._thread
        self._thread = None

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=self._config.stop_timeout_seconds)
            if thread.is_alive():
                logger.warning(
                    "FaceLandmarker thread did not exit within %.2fs; closing handle",
                    self._config.stop_timeout_seconds,
                )

        self._close_handle()

    def _close_handle(self, expected_handle: FaceLandmarkerHandle | None = None) -> None:
        """Deterministically close the MediaPipe FaceLandmarker handle at most once."""
        with self._handle_lock:
            handle = self._handle
            if handle is None:
                return
            if expected_handle is not None and handle is not expected_handle:
                return
            self._handle = None

        try:
            handle.close()
        except Exception:
            logger.warning("Error closing FaceLandmarker handle", exc_info=True)

    def _compute_fps_unlocked(self) -> float:
        if self._state != VisionState.RUNNING or len(self._inference_timestamps) < 2:
            return 0.0
        elapsed = self._inference_timestamps[-1] - self._inference_timestamps[0]
        if elapsed <= 0:
            return 0.0
        return round((len(self._inference_timestamps) - 1) / elapsed, 2)

    def _inference_loop(
        self,
        handle: FaceLandmarkerHandle,
        config: FaceLandmarkerConfig,
        stop_event: threading.Event,
    ) -> None:
        """Poll FrameSampler at configured rate and run Face Landmarker inference."""
        consecutive_failures = 0
        last_timestamp_ms = -1

        try:
            while not stop_event.is_set():
                sampled: CapturedFrame | None = self._sampler.sample(copy_frame=False)
                if sampled is None:
                    if stop_event.wait(config.poll_interval_seconds):
                        break
                    continue

                ts_ms = max(0, int(sampled.monotonic_ts * 1000))
                if ts_ms <= last_timestamp_ms:
                    ts_ms = last_timestamp_ms + 1
                last_timestamp_ms = ts_ms

                infer_start = self._clock()
                try:
                    detection = handle.detect_for_video(sampled.frame, ts_ms)
                except Exception as exc:
                    if stop_event.is_set():
                        break
                    consecutive_failures += 1
                    with self._stats_lock:
                        self._inference_errors += 1

                    if consecutive_failures == 1:
                        logger.warning("FaceLandmarker inference failed: %s", exc)

                    if consecutive_failures >= config.max_consecutive_failures:
                        error_msg = (
                            f"FaceLandmarker inference failed {consecutive_failures} "
                            f"consecutive times: {exc}"
                        )
                        logger.error(error_msg)
                        with self._stats_lock:
                            if not stop_event.is_set():
                                self._state = VisionState.ERROR
                                self._error = error_msg
                        break
                    continue

                infer_end = self._clock()
                if stop_event.is_set():
                    break

                consecutive_failures = 0
                infer_ms = round(max(0.0, (infer_end - infer_start) * 1000.0), 2)
                output = FaceLandmarkerOutput(
                    frame_sequence=sampled.sequence,
                    captured_at=sampled.captured_at,
                    monotonic_ts=sampled.monotonic_ts,
                    processed_at=datetime.now(UTC),
                    inference_time_ms=infer_ms,
                    face_present=detection.face_present,
                    face_count=detection.face_count,
                    landmark_count=detection.landmark_count,
                    landmarks=detection.landmarks,
                    blendshapes=detection.blendshapes,
                    transformation_matrix=detection.transformation_matrix,
                )

                with self._stats_lock:
                    self._processed_frames += 1
                    if detection.face_present:
                        self._faces_detected_frames += 1
                    else:
                        self._no_face_frames += 1
                    self._inference_timestamps.append(infer_end)
                    self._last_inference_ms = infer_ms
                    self._latest_output = output

                if self._on_result is not None:
                    try:
                        self._on_result(output)
                    except Exception:
                        logger.warning("Vision on_result callback raised an error", exc_info=True)
        finally:
            self._close_handle(expected_handle=handle)
            logger.debug("FaceLandmarker inference loop exited")
