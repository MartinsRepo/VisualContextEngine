"""Thread-safe webcam capture with OpenCV V4L2 backend and bounded latest-frame buffer."""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Base exception for camera capture errors."""


class CameraOpenError(CameraError):
    """Raised when the configured camera device cannot be opened."""


class CameraPermissionError(CameraOpenError):
    """Raised when the process lacks OS permissions for the camera device."""


class CameraState(StrEnum):
    """Lifecycle states for the camera capture worker."""

    STOPPED = "stopped"
    RUNNING = "running"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class CameraConfig:
    """Configuration for webcam capture."""

    device: int | str = 0
    width: int = 640
    height: int = 480
    fps: float = 30.0
    use_v4l2: bool = True
    max_consecutive_failures: int = 10
    read_failure_backoff_seconds: float = 0.05
    stop_timeout_seconds: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.device, str) and not self.device.strip():
            raise ValueError("Camera device path must not be empty")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Camera width and height must be positive")
        if self.fps <= 0:
            raise ValueError("Camera FPS must be positive")
        if self.max_consecutive_failures <= 0:
            raise ValueError("max_consecutive_failures must be positive")
        if self.read_failure_backoff_seconds < 0:
            raise ValueError("read_failure_backoff_seconds must be non-negative")
        if self.stop_timeout_seconds <= 0:
            raise ValueError("stop_timeout_seconds must be positive")


@dataclass(frozen=True, slots=True)
class CapturedFrame:
    """Single captured video frame with monotonic and wall-clock metadata.

    Raw frames stay strictly local inside the Python process and are never
    serialized into external API responses.
    """

    frame: Any
    sequence: int
    monotonic_ts: float
    captured_at: datetime
    width: int | None = None
    height: int | None = None

    def copy(self) -> CapturedFrame:
        """Return a shallow wrapper with a copied frame array when supported."""
        copied_frame = self.frame.copy() if hasattr(self.frame, "copy") else self.frame
        return CapturedFrame(
            frame=copied_frame,
            sequence=self.sequence,
            monotonic_ts=self.monotonic_ts,
            captured_at=self.captured_at,
            width=self.width,
            height=self.height,
        )


@dataclass(frozen=True, slots=True)
class CameraStatus:
    """Structured telemetry snapshot for camera capture (never contains raw images)."""

    state: CameraState
    device: int | str
    frame_count: int
    dropped_frames: int
    overwritten_frames: int
    actual_fps: float
    configured_width: int
    configured_height: int
    configured_fps: float
    last_frame_timestamp: datetime | None
    last_frame_monotonic: float | None
    started_at: datetime | None
    error: str | None


class VideoCaptureHandle(Protocol):
    """Minimal protocol matching cv2.VideoCapture for production and mocked cameras."""

    def isOpened(self) -> bool: ...

    def read(self) -> tuple[bool, Any]: ...

    def set(self, prop_id: int, value: float) -> bool: ...

    def get(self, prop_id: int) -> float: ...

    def release(self) -> None: ...


class CameraBackend(Protocol):
    """Factory protocol that opens a camera device and returns a VideoCaptureHandle."""

    def open(self, config: CameraConfig) -> VideoCaptureHandle: ...


class LatestFrameBuffer:
    """Thread-safe single-slot buffer retaining only the newest captured frame.

    Bounded to capacity 1 so slow downstream consumers never cause memory growth
    or latency accumulation.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: CapturedFrame | None = None
        self._unread: bool = False
        self._overwritten_count: int = 0

    @property
    def capacity(self) -> int:
        """Maximum number of frames retained at any time (always 1)."""
        return 1

    @property
    def size(self) -> int:
        """Current number of frames stored (0 or 1)."""
        with self._lock:
            return 1 if self._latest is not None else 0

    @property
    def overwritten_count(self) -> int:
        """Number of unread frames replaced by newer frames."""
        with self._lock:
            return self._overwritten_count

    def put(self, frame: CapturedFrame) -> None:
        """Store the newest frame, immediately discarding any older frame."""
        with self._lock:
            if self._latest is not None and self._unread:
                self._overwritten_count += 1
            self._latest = frame
            self._unread = True

    def get_latest(self, *, copy_frame: bool = False) -> CapturedFrame | None:
        """Return the latest frame without blocking the capture loop."""
        with self._lock:
            frame = self._latest
            if frame is not None:
                self._unread = False
        if copy_frame and frame is not None:
            return frame.copy()
        return frame

    def get_if_newer(
        self,
        last_sequence: int,
        *,
        copy_frame: bool = False,
    ) -> CapturedFrame | None:
        """Return the latest frame only if its sequence exceeds last_sequence."""
        with self._lock:
            frame = self._latest
            if frame is None or frame.sequence <= last_sequence:
                return None
            self._unread = False
        return frame.copy() if copy_frame else frame

    def clear(self) -> None:
        """Discard the stored frame and reset buffer overwrite statistics."""
        with self._lock:
            self._latest = None
            self._unread = False
            self._overwritten_count = 0


def _resolve_linux_device_path(device: int | str) -> Path | None:
    """Resolve an integer index or /dev path to a Linux V4L2 device node."""
    if isinstance(device, int):
        return Path(f"/dev/video{device}")
    if isinstance(device, str) and device.startswith("/dev/"):
        return Path(device)
    return None


class OpenCVV4L2Backend:
    """OpenCV camera backend configured for Linux V4L2 (`cv2.CAP_V4L2`)."""

    def open(self, config: CameraConfig) -> VideoCaptureHandle:
        """Open and configure the webcam using OpenCV."""
        if sys.platform.startswith("linux"):
            device_path = _resolve_linux_device_path(config.device)
            if device_path is not None:
                if not device_path.exists():
                    raise CameraOpenError(
                        f"Camera device {config.device!r} ({device_path}) is not available"
                    )
                if not os.access(device_path, os.R_OK | os.W_OK):
                    raise CameraPermissionError(
                        f"Permission denied accessing camera device {device_path} "
                        "(ensure user belongs to the 'video' group)"
                    )

        try:
            import cv2
        except ImportError as exc:
            raise CameraOpenError(
                "OpenCV (cv2) is not installed; install opencv-python-headless"
            ) from exc

        backend_flag = cv2.CAP_V4L2 if (config.use_v4l2 and hasattr(cv2, "CAP_V4L2")) else 0
        try:
            cap = (
                cv2.VideoCapture(config.device, backend_flag)
                if backend_flag
                else cv2.VideoCapture(config.device)
            )
        except Exception as exc:
            raise CameraOpenError(
                f"Failed to initialize OpenCV VideoCapture for device {config.device!r}: {exc}"
            ) from exc

        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                logger.debug("Ignoring release error on unopened capture handle", exc_info=True)
            raise CameraOpenError(
                f"Camera device {config.device!r} could not be opened"
                + (" with V4L2 backend" if backend_flag else "")
            )

        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(config.height))
        cap.set(cv2.CAP_PROP_FPS, float(config.fps))

        logger.info(
            "Opened camera device=%r backend=%s requested=%dx%d@%.1ffps actual=%.0fx%.0f@%.1ffps",
            config.device,
            "V4L2" if backend_flag else "DEFAULT",
            config.width,
            config.height,
            config.fps,
            cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT),
            cap.get(cv2.CAP_PROP_FPS),
        )
        return cap


def _extract_frame_dimensions(frame: Any) -> tuple[int | None, int | None]:
    """Return (width, height) from a numpy-like frame when available."""
    shape = getattr(frame, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[1]), int(shape[0])
    return None, None


class CameraCapture:
    """Manages a dedicated background camera capture thread with safe lifecycle control."""

    def __init__(
        self,
        config: CameraConfig | None = None,
        backend: CameraBackend | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config or CameraConfig()
        self._backend: CameraBackend = backend or OpenCVV4L2Backend()
        self._clock = clock

        self._buffer = LatestFrameBuffer()
        self._lifecycle_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._handle_lock = threading.Lock()

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._capture_handle: VideoCaptureHandle | None = None

        self._state: CameraState = CameraState.STOPPED
        self._frame_count: int = 0
        self._dropped_frames: int = 0
        self._frame_timestamps: deque[float] = deque(maxlen=30)
        self._last_frame_timestamp: datetime | None = None
        self._last_frame_monotonic: float | None = None
        self._started_at: datetime | None = None
        self._error: str | None = None

    @property
    def buffer(self) -> LatestFrameBuffer:
        """Return the bounded latest-frame buffer (capacity 1)."""
        return self._buffer

    @property
    def config(self) -> CameraConfig:
        """Return the active camera configuration."""
        with self._stats_lock:
            return self._config

    def start(self, config: CameraConfig | None = None) -> CameraStatus:
        """Open the camera and start the dedicated background capture thread.

        If already running, returns the current running status without starting
        a duplicate capture worker.
        """
        with self._lifecycle_lock:
            if (
                self._state == CameraState.RUNNING
                and self._thread is not None
                and self._thread.is_alive()
            ):
                logger.info("Camera capture is already running on device=%r", self._config.device)
                return self.status()

            # Clean up any prior worker/handle (e.g. after an ERROR state)
            self._cleanup_worker_unlocked()

            active_config = config or self._config
            with self._stats_lock:
                self._config = active_config

            try:
                handle = self._backend.open(active_config)
            except CameraOpenError as exc:
                self._record_open_error(str(exc))
                raise
            except Exception as exc:
                error_msg = (
                    f"Unexpected error opening camera device {active_config.device!r}: {exc}"
                )
                self._record_open_error(error_msg)
                raise CameraOpenError(error_msg) from exc

            self._buffer.clear()
            self._stop_event = threading.Event()
            with self._handle_lock:
                self._capture_handle = handle

            started_at = datetime.now(UTC)
            with self._stats_lock:
                self._state = CameraState.RUNNING
                self._frame_count = 0
                self._dropped_frames = 0
                self._frame_timestamps.clear()
                self._last_frame_timestamp = None
                self._last_frame_monotonic = None
                self._started_at = started_at
                self._error = None

            worker = threading.Thread(
                target=self._capture_loop,
                args=(handle, active_config, self._stop_event),
                name="vce-camera-capture",
                daemon=True,
            )
            self._thread = worker
            worker.start()

            logger.info("Started camera capture thread for device=%r", active_config.device)
            return self.status()

    def stop(self) -> CameraStatus:
        """Signal the capture thread to stop, wait cleanly, and release the camera."""
        with self._lifecycle_lock:
            self._cleanup_worker_unlocked()
            self._buffer.clear()
            with self._stats_lock:
                self._state = CameraState.STOPPED
                self._error = None
                self._frame_timestamps.clear()
                self._started_at = None

            logger.info("Stopped camera capture for device=%r", self._config.device)
            return self.status()

    def get_latest_frame(self, *, copy_frame: bool = False) -> CapturedFrame | None:
        """Return the single most recent frame without blocking capture."""
        return self._buffer.get_latest(copy_frame=copy_frame)

    def status(self) -> CameraStatus:
        """Return a thread-safe structured snapshot of camera capture telemetry."""
        overwritten = self._buffer.overwritten_count
        with self._stats_lock:
            actual_fps = self._compute_fps_unlocked()
            return CameraStatus(
                state=self._state,
                device=self._config.device,
                frame_count=self._frame_count,
                dropped_frames=self._dropped_frames,
                overwritten_frames=overwritten,
                actual_fps=actual_fps,
                configured_width=self._config.width,
                configured_height=self._config.height,
                configured_fps=self._config.fps,
                last_frame_timestamp=self._last_frame_timestamp,
                last_frame_monotonic=self._last_frame_monotonic,
                started_at=self._started_at,
                error=self._error,
            )

    def _record_open_error(self, message: str) -> None:
        logger.error("Camera open failed: %s", message)
        self._buffer.clear()
        with self._stats_lock:
            self._state = CameraState.ERROR
            self._frame_count = 0
            self._dropped_frames = 0
            self._frame_timestamps.clear()
            self._last_frame_timestamp = None
            self._last_frame_monotonic = None
            self._started_at = None
            self._error = message

    def _cleanup_worker_unlocked(self) -> None:
        """Stop the active capture thread and release any open handle.

        Caller must hold `_lifecycle_lock`.
        """
        self._stop_event.set()
        thread = self._thread
        self._thread = None

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=self._config.stop_timeout_seconds)
            if thread.is_alive():
                logger.warning(
                    "Camera capture thread did not exit within %.2fs; releasing handle",
                    self._config.stop_timeout_seconds,
                )

        self._release_handle()

    def _release_handle(self, expected_handle: VideoCaptureHandle | None = None) -> None:
        """Deterministically release the camera handle at most once."""
        with self._handle_lock:
            handle = self._capture_handle
            if handle is None:
                return
            if expected_handle is not None and handle is not expected_handle:
                return
            self._capture_handle = None

        try:
            handle.release()
        except Exception:
            logger.warning("Error releasing camera handle", exc_info=True)

    def _compute_fps_unlocked(self) -> float:
        """Calculate rolling capture FPS from recent monotonic timestamps."""
        if self._state != CameraState.RUNNING or len(self._frame_timestamps) < 2:
            return 0.0
        elapsed = self._frame_timestamps[-1] - self._frame_timestamps[0]
        if elapsed <= 0:
            return 0.0
        return round((len(self._frame_timestamps) - 1) / elapsed, 2)

    def _capture_loop(
        self,
        handle: VideoCaptureHandle,
        config: CameraConfig,
        stop_event: threading.Event,
    ) -> None:
        """Continuous background capture loop running independently of API requests."""
        consecutive_failures = 0
        try:
            while not stop_event.is_set():
                read_error_reason: str | None = None
                try:
                    ok, raw_frame = handle.read()
                except Exception as exc:
                    ok, raw_frame = False, None
                    read_error_reason = str(exc)

                if stop_event.is_set():
                    break

                if ok and raw_frame is not None:
                    consecutive_failures = 0
                    mono_ts = self._clock()
                    wall_ts = datetime.now(UTC)
                    width, height = _extract_frame_dimensions(raw_frame)

                    with self._stats_lock:
                        self._frame_count += 1
                        seq = self._frame_count
                        self._frame_timestamps.append(mono_ts)
                        self._last_frame_monotonic = mono_ts
                        self._last_frame_timestamp = wall_ts

                    self._buffer.put(
                        CapturedFrame(
                            frame=raw_frame,
                            sequence=seq,
                            monotonic_ts=mono_ts,
                            captured_at=wall_ts,
                            width=width,
                            height=height,
                        )
                    )
                    continue

                consecutive_failures += 1
                with self._stats_lock:
                    self._dropped_frames += 1

                reason = read_error_reason or "camera returned empty frame"
                if consecutive_failures == 1:
                    logger.warning("Camera frame read failed (%s)", reason)

                if consecutive_failures >= config.max_consecutive_failures:
                    error_msg = (
                        f"Camera read failed {consecutive_failures} consecutive times: {reason}"
                    )
                    logger.error(error_msg)
                    with self._stats_lock:
                        if not stop_event.is_set():
                            self._state = CameraState.ERROR
                            self._error = error_msg
                    break

                if config.read_failure_backoff_seconds > 0:
                    if stop_event.wait(config.read_failure_backoff_seconds):
                        break
        finally:
            self._release_handle(expected_handle=handle)
            logger.debug("Camera capture loop exited for device=%r", config.device)
