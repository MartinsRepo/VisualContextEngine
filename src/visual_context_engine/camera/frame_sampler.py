"""Non-blocking frame sampling interface for downstream vision layers (M3+)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from visual_context_engine.camera.capture import CameraCapture, CapturedFrame, LatestFrameBuffer


@dataclass(frozen=True, slots=True)
class SamplerStats:
    """Diagnostic counters for frame sampling."""

    target_fps: float
    sampled_frames: int
    skipped_frames: int
    last_sequence: int
    last_sampled_monotonic: float | None


class FrameSampler:
    """Rate-limited, non-blocking reader over a LatestFrameBuffer.

    Downstream processors (such as M3 MediaPipe Face Landmarker) pull frames via
    `sample()` at a configured target rate without blocking the camera capture
    loop or accumulating stale frames.
    """

    def __init__(
        self,
        source: LatestFrameBuffer | CameraCapture,
        target_fps: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self._buffer: LatestFrameBuffer = (
            source.buffer if isinstance(source, CameraCapture) else source
        )
        self._target_fps = target_fps
        self._min_interval = 1.0 / target_fps
        self._clock = clock
        self._lock = threading.Lock()

        self._last_sequence: int = 0
        self._last_sampled_monotonic: float | None = None
        self._sampled_frames: int = 0
        self._skipped_frames: int = 0

    @property
    def target_fps(self) -> float:
        """Configured maximum sampling rate in frames per second."""
        return self._target_fps

    def sample(self, *, copy_frame: bool = False) -> CapturedFrame | None:
        """Return the latest unseen frame if the sampling interval has elapsed.

        Returns None immediately when no newer frame is available or the
        configured sampling interval has not yet elapsed.
        """
        with self._lock:
            now = self._clock()
            if (
                self._last_sampled_monotonic is not None
                and (now - self._last_sampled_monotonic) < self._min_interval
            ):
                return None

            frame = self._buffer.get_if_newer(self._last_sequence, copy_frame=copy_frame)
            if frame is None:
                return None

            if self._last_sequence > 0 and frame.sequence > self._last_sequence + 1:
                self._skipped_frames += frame.sequence - self._last_sequence - 1

            self._last_sequence = frame.sequence
            self._last_sampled_monotonic = now
            self._sampled_frames += 1
            return frame

    def get_latest(self, *, copy_frame: bool = False) -> CapturedFrame | None:
        """Peek at the newest buffered frame immediately without applying rate limiting."""
        return self._buffer.get_latest(copy_frame=copy_frame)

    def reset(self) -> None:
        """Reset sampling counters (e.g. when starting or restarting a camera session)."""
        with self._lock:
            self._last_sequence = 0
            self._last_sampled_monotonic = None
            self._sampled_frames = 0
            self._skipped_frames = 0

    def stats(self) -> SamplerStats:
        """Return a snapshot of sampling statistics."""
        with self._lock:
            return SamplerStats(
                target_fps=self._target_fps,
                sampled_frames=self._sampled_frames,
                skipped_frames=self._skipped_frames,
                last_sequence=self._last_sequence,
                last_sampled_monotonic=self._last_sampled_monotonic,
            )
