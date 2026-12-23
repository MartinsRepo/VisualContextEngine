"""Unit tests for CameraCapture, LatestFrameBuffer, FrameSampler, and OpenCVV4L2Backend."""

from __future__ import annotations

import builtins
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from visual_context_engine.camera.capture import (
    CameraCapture,
    CameraConfig,
    CameraOpenError,
    CameraPermissionError,
    CameraState,
    CapturedFrame,
    LatestFrameBuffer,
    OpenCVV4L2Backend,
)
from visual_context_engine.camera.frame_sampler import FrameSampler


class FakeVideoCaptureHandle:
    """In-memory test double implementing VideoCaptureHandle."""

    def __init__(
        self,
        *,
        opened: bool = True,
        read_delay: float = 0.002,
        fail_after: int | None = None,
        fail_count_then_recover: int = 0,
        raise_on_read: Exception | None = None,
        width: int = 64,
        height: int = 48,
    ) -> None:
        self._opened = opened
        self._read_delay = read_delay
        self._fail_after = fail_after
        self._fail_count_then_recover = fail_count_then_recover
        self._raise_on_read = raise_on_read
        self._width = width
        self._height = height

        self.read_calls = 0
        self.release_calls = 0
        self.props: dict[int, float] = {}
        self._lock = threading.Lock()

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, Any]:
        if self._read_delay > 0:
            time.sleep(self._read_delay)
        with self._lock:
            self.read_calls += 1
            call_num = self.read_calls
            if not self._opened:
                return False, None
            if self._raise_on_read is not None:
                raise self._raise_on_read
            if self._fail_count_then_recover > 0 and call_num <= self._fail_count_then_recover:
                return False, None
            if self._fail_after is not None and call_num > self._fail_after:
                return False, None
            frame = np.full((self._height, self._width, 3), call_num % 256, dtype=np.uint8)
            return True, frame

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def get(self, prop_id: int) -> float:
        return self.props.get(prop_id, 0.0)

    def release(self) -> None:
        with self._lock:
            self.release_calls += 1
            self._opened = False


class FakeCameraBackend:
    """Configurable fake CameraBackend for deterministic unit testing."""

    def __init__(
        self,
        handle_factory: Callable[[CameraConfig], FakeVideoCaptureHandle] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._handle_factory = handle_factory or (lambda cfg: FakeVideoCaptureHandle())
        self.error = error
        self.open_calls: list[CameraConfig] = []
        self.handles: list[FakeVideoCaptureHandle] = []

    def open(self, config: CameraConfig) -> FakeVideoCaptureHandle:
        self.open_calls.append(config)
        if self.error is not None:
            raise self.error
        handle = self._handle_factory(config)
        self.handles.append(handle)
        return handle


def _wait_until(predicate: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("Condition was not met before timeout")


def test_latest_frame_buffer_overwrites_older_frames_and_stays_bounded_to_one() -> None:
    buf = LatestFrameBuffer()
    assert buf.capacity == 1
    assert buf.size == 0
    assert buf.get_latest() is None

    for seq in range(1, 6):
        arr = np.full((8, 8, 3), seq, dtype=np.uint8)
        buf.put(
            CapturedFrame(
                frame=arr,
                sequence=seq,
                monotonic_ts=float(seq),
                captured_at=datetime.now(UTC),
                width=8,
                height=8,
            )
        )
        assert buf.size == 1

    assert buf.overwritten_count == 4
    latest = buf.get_latest(copy_frame=True)
    assert latest is not None
    assert latest.sequence == 5
    assert int(latest.frame[0, 0, 0]) == 5

    # Mutating copied frame must not mutate buffered frame
    latest.frame[0, 0, 0] = 99
    stored = buf.get_latest()
    assert stored is not None
    assert int(stored.frame[0, 0, 0]) == 5

    # get_if_newer returns None when no newer sequence exists
    assert buf.get_if_newer(5) is None
    assert buf.get_if_newer(4) is stored

    buf.clear()
    assert buf.size == 0
    assert buf.overwritten_count == 0
    assert buf.get_latest() is None


def test_frame_sampler_respects_target_fps_and_tracks_skipped_frames() -> None:
    buf = LatestFrameBuffer()
    now = [10.0]
    sampler = FrameSampler(buf, target_fps=10.0, clock=lambda: now[0])

    # Empty buffer returns None immediately
    assert sampler.sample() is None

    # Push frame 1 -> sampled immediately
    buf.put(CapturedFrame(frame="f1", sequence=1, monotonic_ts=10.0, captured_at=datetime.now(UTC)))
    s1 = sampler.sample()
    assert s1 is not None and s1.sequence == 1

    # Push frames 2, 3, 4 within the 100ms sampling interval -> rate limited
    now[0] = 10.05
    for seq in (2, 3, 4):
        buf.put(
            CapturedFrame(
                frame=f"f{seq}",
                sequence=seq,
                monotonic_ts=now[0],
                captured_at=datetime.now(UTC),
            )
        )
    assert sampler.sample() is None

    # Once >= 0.1s has elapsed, only newest frame (#4) is sampled; frames 2 & 3 counted as skipped
    now[0] = 10.12
    s4 = sampler.sample()
    assert s4 is not None and s4.sequence == 4

    # Calling again with same sequence returns None even after interval passes
    now[0] = 10.50
    assert sampler.sample() is None

    stats = sampler.stats()
    assert stats.sampled_frames == 2
    assert stats.skipped_frames == 2
    assert stats.last_sequence == 4

    sampler.reset()
    assert sampler.stats().sampled_frames == 0
    assert sampler.stats().last_sequence == 0


def test_camera_capture_start_continuous_read_overwrite_and_clean_stop() -> None:
    backend = FakeCameraBackend(
        handle_factory=lambda cfg: FakeVideoCaptureHandle(read_delay=0.002, width=320, height=240)
    )
    capture = CameraCapture(
        config=CameraConfig(device=0, width=320, height=240, fps=30.0),
        backend=backend,
    )

    initial = capture.status()
    assert initial.state == CameraState.STOPPED
    assert initial.frame_count == 0
    assert initial.last_frame_timestamp is None

    started = capture.start()
    assert started.state == CameraState.RUNNING
    assert started.started_at is not None

    # Wait until multiple frames have been captured and older frames overwritten
    _wait_until(lambda: capture.status().frame_count >= 10)

    running_status = capture.status()
    assert running_status.state == CameraState.RUNNING
    assert running_status.frame_count >= 10
    assert running_status.overwritten_frames >= 1
    assert running_status.actual_fps > 0.0
    assert running_status.last_frame_timestamp is not None
    assert running_status.error is None
    assert capture.buffer.size == 1

    latest = capture.get_latest_frame()
    assert latest is not None
    assert latest.width == 320
    assert latest.height == 240
    assert latest.sequence >= 10

    # Calling start again while running must be idempotent (no duplicate handle/thread)
    capture.start()
    assert len(backend.open_calls) == 1

    stopped = capture.stop()
    assert stopped.state == CameraState.STOPPED
    assert stopped.error is None
    assert capture.get_latest_frame() is None
    assert capture.buffer.size == 0
    assert backend.handles[0].release_calls == 1

    # Calling stop again is a safe no-op and does not double-release
    capture.stop()
    assert backend.handles[0].release_calls == 1


def test_camera_capture_concurrent_starts_open_device_once() -> None:
    backend = FakeCameraBackend(handle_factory=lambda cfg: FakeVideoCaptureHandle(read_delay=0.005))
    capture = CameraCapture(config=CameraConfig(device=0), backend=backend)

    barrier = threading.Barrier(4)
    errors: list[Exception] = []

    def worker() -> None:
        try:
            barrier.wait()
            capture.start()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2.0)

    try:
        assert not errors
        assert len(backend.open_calls) == 1
        assert capture.status().state == CameraState.RUNNING
    finally:
        capture.stop()


def test_camera_capture_handles_open_failure_and_recovers() -> None:
    backend = FakeCameraBackend(error=CameraPermissionError("Permission denied on /dev/video0"))
    capture = CameraCapture(config=CameraConfig(device="/dev/video0"), backend=backend)

    with pytest.raises(CameraPermissionError, match="Permission denied"):
        capture.start()

    err_status = capture.status()
    assert err_status.state == CameraState.ERROR
    assert err_status.error is not None and "Permission denied" in err_status.error
    assert err_status.frame_count == 0
    assert capture.get_latest_frame() is None

    # Recover once camera becomes available
    backend.error = None
    recovered = capture.start()
    try:
        assert recovered.state == CameraState.RUNNING
        assert recovered.error is None
        _wait_until(lambda: capture.status().frame_count >= 3)
    finally:
        capture.stop()


def test_camera_capture_tolerates_transient_read_failures() -> None:
    backend = FakeCameraBackend(
        handle_factory=lambda cfg: FakeVideoCaptureHandle(
            read_delay=0.001,
            fail_count_then_recover=3,
        )
    )
    capture = CameraCapture(
        config=CameraConfig(
            device=0,
            max_consecutive_failures=5,
            read_failure_backoff_seconds=0.001,
        ),
        backend=backend,
    )

    capture.start()
    try:
        _wait_until(lambda: capture.status().frame_count >= 5)
        st = capture.status()
        assert st.state == CameraState.RUNNING
        assert st.dropped_frames == 3
        assert st.error is None
    finally:
        capture.stop()


def test_camera_capture_transitions_to_error_on_consecutive_read_failures() -> None:
    backend = FakeCameraBackend(
        handle_factory=lambda cfg: FakeVideoCaptureHandle(
            read_delay=0.001,
            fail_after=2,
        )
    )
    capture = CameraCapture(
        config=CameraConfig(
            device=0,
            max_consecutive_failures=3,
            read_failure_backoff_seconds=0.001,
        ),
        backend=backend,
    )

    capture.start()
    _wait_until(lambda: capture.status().state == CameraState.ERROR)

    err_status = capture.status()
    assert err_status.state == CameraState.ERROR
    assert err_status.frame_count == 2
    assert err_status.dropped_frames == 3
    assert err_status.error is not None
    assert "3 consecutive times" in err_status.error
    # Handle is released deterministically when the loop exits on error
    _wait_until(lambda: backend.handles[0].release_calls == 1)

    stopped = capture.stop()
    assert stopped.state == CameraState.STOPPED
    assert stopped.error is None
    assert backend.handles[0].release_calls == 1


def test_camera_capture_handles_read_exception_without_crashing() -> None:
    backend = FakeCameraBackend(
        handle_factory=lambda cfg: FakeVideoCaptureHandle(
            read_delay=0.001,
            raise_on_read=RuntimeError("USB camera disconnected"),
        )
    )
    capture = CameraCapture(
        config=CameraConfig(
            device=0,
            max_consecutive_failures=2,
            read_failure_backoff_seconds=0.001,
        ),
        backend=backend,
    )

    capture.start()
    _wait_until(lambda: capture.status().state == CameraState.ERROR)

    err_status = capture.status()
    assert err_status.state == CameraState.ERROR
    assert err_status.error is not None
    assert "USB camera disconnected" in err_status.error
    capture.stop()


def test_opencv_v4l2_backend_uses_cap_v4l2_and_sets_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_calls: list[tuple[Any, ...]] = []
    fake_handle = FakeVideoCaptureHandle(opened=True)

    fake_cv2 = SimpleNamespace(
        CAP_V4L2=200,
        CAP_PROP_BUFFERSIZE=38,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        VideoCapture=lambda *args: (created_calls.append(args), fake_handle)[1],
    )

    monkeypatch.setattr("visual_context_engine.camera.capture.sys.platform", "linux")
    monkeypatch.setattr("visual_context_engine.camera.capture.Path.exists", lambda self: True)
    monkeypatch.setattr("visual_context_engine.camera.capture.os.access", lambda p, m: True)

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "cv2":
            return fake_cv2
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    backend = OpenCVV4L2Backend()
    handle = backend.open(CameraConfig(device=0, width=1280, height=720, fps=30.0, use_v4l2=True))

    assert handle is fake_handle
    assert created_calls == [(0, 200)]
    assert fake_handle.props[38] == 1.0
    assert fake_handle.props[3] == 1280.0
    assert fake_handle.props[4] == 720.0
    assert fake_handle.props[5] == 30.0


def test_opencv_v4l2_backend_reports_missing_and_permission_denied(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = OpenCVV4L2Backend()
    monkeypatch.setattr("visual_context_engine.camera.capture.sys.platform", "linux")

    monkeypatch.setattr("visual_context_engine.camera.capture.Path.exists", lambda self: False)
    with pytest.raises(CameraOpenError, match="not available"):
        backend.open(CameraConfig(device="/dev/video99"))

    monkeypatch.setattr("visual_context_engine.camera.capture.Path.exists", lambda self: True)
    monkeypatch.setattr("visual_context_engine.camera.capture.os.access", lambda p, m: False)
    with pytest.raises(CameraPermissionError, match="Permission denied"):
        backend.open(CameraConfig(device="/dev/video0"))
