"""Unit and fixture tests for MediaPipe Face Landmarker wrapper and worker (M3)."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from visual_context_engine.camera.capture import CapturedFrame, LatestFrameBuffer
from visual_context_engine.camera.frame_sampler import FrameSampler
from visual_context_engine.vision.face_landmarker import (
    DetectionData,
    FaceLandmarkerConfig,
    FaceLandmarkerOutput,
    FaceLandmarkerWorker,
    InferenceError,
    ModelInitializationError,
    NormalizedLandmarkPoint,
    VisionState,
    _bgr_frame_to_rgb,
    parse_mediapipe_result,
    verify_model_file,
)


def _make_landmarks(count: int) -> tuple[NormalizedLandmarkPoint, ...]:
    return tuple(
        NormalizedLandmarkPoint(x=0.1 + i * 0.001, y=0.2 + i * 0.001, z=-0.01)
        for i in range(count)
    )


def _make_identity_matrix() -> tuple[tuple[float, ...], ...]:
    return (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )


class FakeFaceLandmarkerHandle:
    """In-memory FaceLandmarkerHandle double for deterministic inference tests."""

    def __init__(
        self,
        detections: list[DetectionData | Exception] | None = None,
        default_detection: DetectionData | None = None,
    ) -> None:
        self._detections = list(detections) if detections is not None else []
        self._default = default_detection or DetectionData(
            face_present=True,
            face_count=1,
            landmarks=_make_landmarks(478),
            blendshapes={"eyeBlinkLeft": 0.12, "jawOpen": 0.05},
            transformation_matrix=_make_identity_matrix(),
        )
        self.timestamps_ms: list[int] = []
        self.close_calls = 0
        self._lock = threading.Lock()

    def detect_for_video(self, frame_bgr: Any, timestamp_ms: int) -> DetectionData:
        with self._lock:
            self.timestamps_ms.append(timestamp_ms)
            if self._detections:
                item = self._detections.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item
            return self._default

    def close(self) -> None:
        with self._lock:
            self.close_calls += 1


class FakeFaceLandmarkerBackend:
    """Configurable backend factory for FaceLandmarkerWorker unit tests."""

    def __init__(
        self,
        handle_factory: Callable[[FaceLandmarkerConfig], FakeFaceLandmarkerHandle] | None = None,
        init_error: Exception | None = None,
    ) -> None:
        self._handle_factory = handle_factory or (lambda cfg: FakeFaceLandmarkerHandle())
        self.init_error = init_error
        self.create_calls: list[FaceLandmarkerConfig] = []
        self.handles: list[FakeFaceLandmarkerHandle] = []

    def create(self, config: FaceLandmarkerConfig) -> FakeFaceLandmarkerHandle:
        self.create_calls.append(config)
        if self.init_error is not None:
            raise self.init_error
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


def test_verify_model_file_validates_existence_and_sha256(tmp_path: Path) -> None:
    missing = tmp_path / "missing.task"
    with pytest.raises(ModelInitializationError, match="not found"):
        verify_model_file(missing)

    empty = tmp_path / "empty.task"
    empty.write_bytes(b"")
    with pytest.raises(ModelInitializationError, match="empty"):
        verify_model_file(empty)

    model_file = tmp_path / "face_landmarker.task"
    payload = b"synthetic-mediapipe-task-bundle"
    model_file.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    assert verify_model_file(model_file) == model_file
    assert verify_model_file(model_file, expected_sha256=digest.upper()) == model_file

    with pytest.raises(ModelInitializationError, match="SHA-256 mismatch"):
        verify_model_file(model_file, expected_sha256="0" * 64)


def test_parse_mediapipe_result_handles_478_468_and_no_face_fixtures() -> None:
    # Fixture 1: 478 landmarks + blendshapes + 4x4 transformation matrix
    raw_landmarks_478 = [
        SimpleNamespace(x=0.5, y=0.4, z=-0.02, visibility=0.99, presence=0.98) for _ in range(478)
    ]
    raw_blendshapes = [
        SimpleNamespace(category_name="eyeBlinkLeft", score=0.73123456),
        SimpleNamespace(category_name="jawOpen", score=0.15),
    ]
    raw_matrix = np.eye(4, dtype=np.float32)
    mp_result = SimpleNamespace(
        face_landmarks=[raw_landmarks_478],
        face_blendshapes=[raw_blendshapes],
        facial_transformation_matrixes=[raw_matrix],
    )

    parsed = parse_mediapipe_result(mp_result)
    assert parsed.face_present is True
    assert parsed.face_count == 1
    assert parsed.landmark_count == 478
    assert parsed.blendshapes == {"eyeBlinkLeft": 0.731235, "jawOpen": 0.15}
    assert parsed.transformation_matrix is not None
    assert len(parsed.transformation_matrix) == 4
    assert parsed.transformation_matrix[0] == (1.0, 0.0, 0.0, 0.0)

    # Fixture 2: 468 landmarks with blendshapes & matrix disabled (no hard-coded count)
    raw_landmarks_468 = [SimpleNamespace(x=0.2, y=0.3, z=0.0) for _ in range(468)]
    mp_result_468 = SimpleNamespace(
        face_landmarks=[raw_landmarks_468],
        face_blendshapes=[],
        facial_transformation_matrixes=[],
    )
    parsed_468 = parse_mediapipe_result(mp_result_468)
    assert parsed_468.face_present is True
    assert parsed_468.landmark_count == 468
    assert parsed_468.blendshapes == {}
    assert parsed_468.transformation_matrix is None

    # Fixture 3: no face detected
    mp_no_face = SimpleNamespace(
        face_landmarks=[],
        face_blendshapes=[],
        facial_transformation_matrixes=[],
    )
    parsed_none = parse_mediapipe_result(mp_no_face)
    assert parsed_none.face_present is False
    assert parsed_none.face_count == 0
    assert parsed_none.landmark_count == 0
    assert parsed_none.blendshapes == {}
    assert parsed_none.transformation_matrix is None


def test_bgr_frame_to_rgb_swaps_channels_and_validates_shape() -> None:
    bgr = np.zeros((4, 6, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10  # Blue
    bgr[:, :, 1] = 20  # Green
    bgr[:, :, 2] = 30  # Red

    rgb = _bgr_frame_to_rgb(bgr)
    assert rgb.shape == (4, 6, 3)
    assert rgb.flags["C_CONTIGUOUS"]
    assert tuple(rgb[0, 0]) == (30, 20, 10)

    with pytest.raises(InferenceError, match="Expected HxWx3"):
        _bgr_frame_to_rgb(np.zeros((4, 6), dtype=np.uint8))


def test_worker_processes_face_and_no_face_frames_with_monotonic_timestamps() -> None:
    buf = LatestFrameBuffer()
    sampler = FrameSampler(buf, target_fps=1000.0)
    detections = [
        DetectionData(
            face_present=True,
            face_count=1,
            landmarks=_make_landmarks(478),
            blendshapes={"eyeBlinkLeft": 0.25},
            transformation_matrix=_make_identity_matrix(),
        ),
        DetectionData(face_present=False, face_count=0),
        DetectionData(
            face_present=True,
            face_count=1,
            landmarks=_make_landmarks(478),
            blendshapes={"eyeBlinkLeft": 0.85},
            transformation_matrix=_make_identity_matrix(),
        ),
    ]
    handle = FakeFaceLandmarkerHandle(detections=detections)
    backend = FakeFaceLandmarkerBackend(handle_factory=lambda cfg: handle)
    callback_outputs: list[FaceLandmarkerOutput] = []

    worker = FaceLandmarkerWorker(
        frame_sampler=sampler,
        config=FaceLandmarkerConfig(poll_interval_seconds=0.002),
        backend=backend,
        on_result=callback_outputs.append,
    )

    worker.start()
    try:
        # Push 3 frames with identical monotonic_ts to verify strict monotonic timestamp clamping
        for seq in range(1, 4):
            buf.put(
                CapturedFrame(
                    frame=np.zeros((32, 32, 3), dtype=np.uint8),
                    sequence=seq,
                    monotonic_ts=10.0,
                    captured_at=datetime.now(UTC),
                    width=32,
                    height=32,
                )
            )
            _wait_until(lambda target=seq: worker.status().processed_frames >= target)

        st = worker.status()
        assert st.state == VisionState.RUNNING
        assert st.processed_frames == 3
        assert st.faces_detected_frames == 2
        assert st.no_face_frames == 1
        assert st.inference_errors == 0
        assert st.face_present is True
        assert st.landmark_count == 478
        assert st.has_blendshapes is True
        assert st.has_transformation_matrix is True

        # Timestamps passed to detect_for_video must be strictly increasing
        assert handle.timestamps_ms == [10000, 10001, 10002]
        assert len(callback_outputs) == 3
        assert callback_outputs[1].face_present is False
        assert callback_outputs[2].blendshapes["eyeBlinkLeft"] == 0.85

        # Idempotent start does not create a duplicate handle
        worker.start()
        assert len(backend.create_calls) == 1
    finally:
        stopped = worker.stop()

    assert stopped.state == VisionState.STOPPED
    assert worker.get_latest_result() is None
    assert handle.close_calls == 1
    # Idempotent stop does not double-close
    worker.stop()
    assert handle.close_calls == 1


def test_worker_handles_model_init_error_and_recovers() -> None:
    buf = LatestFrameBuffer()
    sampler = FrameSampler(buf, target_fps=100.0)
    backend = FakeFaceLandmarkerBackend(
        init_error=ModelInitializationError("Missing face_landmarker.task")
    )
    worker = FaceLandmarkerWorker(
        frame_sampler=sampler,
        config=FaceLandmarkerConfig(poll_interval_seconds=0.002),
        backend=backend,
    )

    with pytest.raises(ModelInitializationError, match="Missing face_landmarker.task"):
        worker.start()

    err_status = worker.status()
    assert err_status.state == VisionState.ERROR
    assert err_status.error is not None and "Missing face_landmarker.task" in err_status.error

    # Recovers cleanly once model becomes available
    backend.init_error = None
    recovered = worker.start()
    try:
        assert recovered.state == VisionState.RUNNING
        assert recovered.error is None
    finally:
        worker.stop()


def test_worker_transitions_to_error_after_consecutive_inference_failures() -> None:
    buf = LatestFrameBuffer()
    sampler = FrameSampler(buf, target_fps=1000.0)
    handle = FakeFaceLandmarkerHandle(
        detections=[
            InferenceError("bad frame 1"),
            InferenceError("bad frame 2"),
            InferenceError("bad frame 3"),
        ]
    )
    backend = FakeFaceLandmarkerBackend(handle_factory=lambda cfg: handle)
    worker = FaceLandmarkerWorker(
        frame_sampler=sampler,
        config=FaceLandmarkerConfig(
            max_consecutive_failures=3,
            poll_interval_seconds=0.002,
        ),
        backend=backend,
    )

    worker.start()
    for seq in range(1, 4):
        buf.put(
            CapturedFrame(
                frame=np.zeros((16, 16, 3), dtype=np.uint8),
                sequence=seq,
                monotonic_ts=float(seq),
                captured_at=datetime.now(UTC),
            )
        )
        _wait_until(lambda target=seq: worker.status().inference_errors >= target)

    _wait_until(lambda: worker.status().state == VisionState.ERROR)
    st = worker.status()
    assert st.state == VisionState.ERROR
    assert st.inference_errors == 3
    assert st.error is not None and "3 consecutive times" in st.error
    _wait_until(lambda: handle.close_calls == 1)

    stopped = worker.stop()
    assert stopped.state == VisionState.STOPPED
    assert stopped.error is None
    assert handle.close_calls == 1
