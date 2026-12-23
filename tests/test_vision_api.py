"""Integration tests for M3 MediaPipe Face Landmarker REST API endpoints."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from visual_context_engine.camera.capture import CameraConfig
from visual_context_engine.config import Settings
from visual_context_engine.main import create_app
from visual_context_engine.session.manager import SessionManager
from visual_context_engine.vision.face_landmarker import (
    DetectionData,
    FaceLandmarkerConfig,
    ModelInitializationError,
    NormalizedLandmarkPoint,
)


class SimulatedCameraHandle:
    def __init__(self, width: int = 320, height: int = 240) -> None:
        self._opened = True
        self._width = width
        self._height = height
        self.release_calls = 0

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, Any]:
        time.sleep(0.002)
        if not self._opened:
            return False, None
        return True, np.zeros((self._height, self._width, 3), dtype=np.uint8)

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        return 0.0

    def release(self) -> None:
        self.release_calls += 1
        self._opened = False


class SimulatedCameraBackend:
    def __init__(self) -> None:
        self.handles: list[SimulatedCameraHandle] = []

    def open(self, config: CameraConfig) -> SimulatedCameraHandle:
        handle = SimulatedCameraHandle(width=config.width, height=config.height)
        self.handles.append(handle)
        return handle


class SimulatedVisionHandle:
    def __init__(self, landmark_count: int = 478) -> None:
        self.close_calls = 0
        self._detection = DetectionData(
            face_present=True,
            face_count=1,
            landmarks=tuple(
                NormalizedLandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(landmark_count)
            ),
            blendshapes={"eyeBlinkLeft": 0.11, "mouthSmileLeft": 0.42},
            transformation_matrix=(
                (1.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ),
        )

    def detect_for_video(self, frame_bgr: Any, timestamp_ms: int) -> DetectionData:
        return self._detection

    def close(self) -> None:
        self.close_calls += 1


class SimulatedVisionBackend:
    def __init__(self, init_error: Exception | None = None) -> None:
        self.init_error = init_error
        self.handles: list[SimulatedVisionHandle] = []
        self.configs: list[FaceLandmarkerConfig] = []

    def create(self, config: FaceLandmarkerConfig) -> SimulatedVisionHandle:
        self.configs.append(config)
        if self.init_error is not None:
            raise self.init_error
        handle = SimulatedVisionHandle()
        self.handles.append(handle)
        return handle


def _build_client(
    cam_backend: SimulatedCameraBackend,
    vis_backend: SimulatedVisionBackend,
) -> TestClient:
    settings = Settings(
        _env_file=None,
        service_name="test-vce",
        environment="test",
        log_level="WARNING",
        frame_sampler_target_fps=100.0,
        vision_poll_interval_seconds=0.002,
    )
    manager = SessionManager(
        settings=settings,
        backend=cam_backend,
        vision_backend=vis_backend,
    )
    return TestClient(create_app(settings=settings, session_manager=manager))


def test_vision_lifecycle_requires_camera_and_exposes_structured_results() -> None:
    cam_backend = SimulatedCameraBackend()
    vis_backend = SimulatedVisionBackend()
    client = _build_client(cam_backend, vis_backend)

    with client:
        # Initial state: stopped, latest unavailable
        init_status = client.get("/vision/status").json()
        assert init_status["service_state"] == "stopped"
        assert init_status["state"] == "stopped"
        assert init_status["running"] is False

        init_latest = client.get("/vision/latest").json()
        assert init_latest["available"] is False
        assert init_latest["service_state"] == "stopped"

        init_features = client.get("/features/latest").json()
        assert init_features["available"] is False
        assert init_features["schema_version"] == "1.0"
        assert init_features["service_state"] == "stopped"

        init_history = client.get("/features/history").json()
        assert init_history["available"] is False
        assert init_history["sample_count"] == 0
        assert init_history["recent_events"] == []

        # Starting vision before camera fails with 409 Conflict
        conflict_resp = client.post("/vision/start")
        assert conflict_resp.status_code == 409

        # Start camera -> service enters PAUSED
        assert client.post("/camera/start").status_code == 200
        paused_status = client.get("/vision/status").json()
        assert paused_status["service_state"] == "paused"
        assert paused_status["state"] == "stopped"

        # Start vision -> service enters ACTIVE
        start_vis = client.post("/vision/start")
        assert start_vis.status_code == 200
        assert start_vis.json()["service_state"] == "active"
        assert start_vis.json()["running"] is True

        # Wait for processed inference frames
        deadline = time.monotonic() + 2.0
        latest_data: dict[str, Any] = {}
        while time.monotonic() < deadline:
            resp = client.get("/vision/latest")
            assert resp.status_code == 200
            latest_data = resp.json()
            if latest_data["available"]:
                break
            time.sleep(0.01)

        assert latest_data["available"] is True
        assert latest_data["service_state"] == "active"
        assert latest_data["face_present"] is True
        assert latest_data["landmark_count"] == 478
        assert latest_data["blendshapes"]["eyeBlinkLeft"] == 0.11
        assert len(latest_data["transformation_matrix"]) == 4
        # Raw landmarks omitted by default; raw frames never exposed
        assert latest_data["landmarks"] is None
        assert "frame" not in latest_data
        assert "image" not in latest_data

        # Diagnostic opt-in returns landmarks
        diag = client.get("/vision/latest?include_landmarks=true").json()
        assert diag["landmarks"] is not None
        assert len(diag["landmarks"]) == 478

        # M4 normalized features endpoint returns compact features with zero raw landmarks/images
        feat_resp = client.get("/features/latest")
        assert feat_resp.status_code == 200
        feat = feat_resp.json()
        assert feat["available"] is True
        assert feat["schema_version"] == "1.0"
        assert feat["face_present"] is True
        assert feat["head_pose"]["is_frontal"] is True
        assert feat["eyes"]["gaze_estimate"]["is_approximate"] is True
        assert feat["mouth"]["mouth_open_indicator"] is False
        assert feat["selected_blendshapes"]["eyeBlinkLeft"] == 0.11
        assert feat["quality"]["landmark_count"] == 478
        assert "landmarks" not in feat
        assert "frame" not in feat
        assert "image" not in feat

        # M5 bounded temporal history endpoint aggregates processed snapshots
        hist_resp = client.get("/features/history?window_seconds=10&max_events=20")
        assert hist_resp.status_code == 200
        hist = hist_resp.json()
        assert hist["available"] is True
        assert hist["sample_count"] >= 1
        assert hist["face_present_samples"] >= 1
        assert hist["head_motion"]["sample_count"] >= 1
        assert hist["eye_summary"]["sample_count"] >= 1
        assert hist["mouth_movement"]["sample_count"] >= 1
        assert "landmarks" not in hist
        assert "frame" not in hist
        assert "image" not in hist

        # Stopping vision keeps camera running (PAUSED) and clears stale features & temporal state
        stop_vis = client.post("/vision/stop")
        assert stop_vis.status_code == 200
        assert stop_vis.json()["service_state"] == "paused"
        assert stop_vis.json()["state"] == "stopped"
        assert vis_backend.handles[0].close_calls == 1
        assert client.get("/camera/status").json()["running"] is True
        assert client.get("/features/latest").json()["available"] is False
        assert client.get("/features/history").json()["available"] is False
        assert client.get("/features/history").json()["sample_count"] == 0

        # Restart vision, then stop camera -> both vision and camera stop cleanly
        assert client.post("/vision/start").status_code == 200
        assert client.post("/camera/stop").status_code == 200
        assert client.get("/vision/status").json()["service_state"] == "stopped"
        assert vis_backend.handles[1].close_calls == 1
        assert cam_backend.handles[0].release_calls == 1


def test_vision_start_returns_503_on_model_initialization_error() -> None:
    cam_backend = SimulatedCameraBackend()
    vis_backend = SimulatedVisionBackend(
        init_error=ModelInitializationError("Model file models/face_landmarker.task not found")
    )
    client = _build_client(cam_backend, vis_backend)

    with client:
        assert client.post("/camera/start").status_code == 200

        resp = client.post("/vision/start")
        assert resp.status_code == 503
        body = resp.json()
        assert body["state"] == "error"
        assert body["running"] is False
        assert "not found" in body["error"]
        # Camera stays running (service PAUSED), API stays healthy
        assert body["service_state"] == "paused"
        assert client.get("/health").status_code == 200


def test_lifespan_shutdown_closes_vision_and_camera_handles() -> None:
    cam_backend = SimulatedCameraBackend()
    vis_backend = SimulatedVisionBackend()
    client = _build_client(cam_backend, vis_backend)

    with client:
        assert client.post("/camera/start").status_code == 200
        assert client.post("/vision/start").status_code == 200
        assert vis_backend.handles[0].close_calls == 0
        assert cam_backend.handles[0].release_calls == 0

    assert vis_backend.handles[0].close_calls == 1
    assert cam_backend.handles[0].release_calls == 1
