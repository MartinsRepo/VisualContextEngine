"""Integration tests for camera control REST API endpoints using mocked cameras."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from visual_context_engine.camera.capture import CameraConfig, CameraOpenError
from visual_context_engine.config import Settings
from visual_context_engine.main import create_app
from visual_context_engine.session.manager import SessionManager


class SimulatedHandle:
    """Minimal simulated OpenCV VideoCapture handle for API tests."""

    def __init__(self, width: int = 640, height: int = 480) -> None:
        self._opened = True
        self._width = width
        self._height = height
        self.release_calls = 0
        self._counter = 0

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, Any]:
        time.sleep(0.002)
        if not self._opened:
            return False, None
        self._counter += 1
        frame = np.zeros((self._height, self._width, 3), dtype=np.uint8)
        return True, frame

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        return 0.0

    def release(self) -> None:
        self.release_calls += 1
        self._opened = False


class SimulatedBackend:
    """Simulated camera backend for FastAPI route tests."""

    def __init__(self, fail_error: Exception | None = None) -> None:
        self.fail_error = fail_error
        self.opened_configs: list[CameraConfig] = []
        self.handles: list[SimulatedHandle] = []

    def open(self, config: CameraConfig) -> SimulatedHandle:
        self.opened_configs.append(config)
        if self.fail_error is not None:
            raise self.fail_error
        handle = SimulatedHandle(width=config.width, height=config.height)
        self.handles.append(handle)
        return handle


def _build_test_app(backend: SimulatedBackend) -> tuple[TestClient, SessionManager]:
    settings = Settings(
        _env_file=None,
        service_name="test-vce",
        environment="test",
        log_level="WARNING",
        camera_device=0,
        camera_width=640,
        camera_height=480,
        camera_fps=30.0,
    )
    manager = SessionManager(settings=settings, backend=backend)
    app = create_app(settings=settings, session_manager=manager)
    return TestClient(app), manager


def test_camera_start_status_stop_endpoints() -> None:
    backend = SimulatedBackend()
    client, _ = _build_test_app(backend)

    with client:
        # Initial status is stopped and exposes no image data
        status_resp = client.get("/camera/status")
        assert status_resp.status_code == 200
        initial = status_resp.json()
        assert initial["state"] == "stopped"
        assert initial["running"] is False
        assert initial["frame_count"] == 0
        assert initial["error"] is None
        assert "frame" not in initial
        assert "image" not in initial

        # Start camera with optional overrides
        start_resp = client.post(
            "/camera/start",
            json={"device": "/dev/video2", "width": 1280, "height": 720, "fps": 15.0},
        )
        assert start_resp.status_code == 200
        started = start_resp.json()
        assert started["state"] == "running"
        assert started["running"] is True
        assert started["device"] == "/dev/video2"
        assert started["configured_width"] == 1280
        assert started["configured_height"] == 720
        assert started["configured_fps"] == 15.0

        # Wait briefly for frames to be captured
        deadline = time.monotonic() + 2.0
        running_data = started
        while time.monotonic() < deadline:
            resp = client.get("/camera/status")
            assert resp.status_code == 200
            running_data = resp.json()
            if running_data["frame_count"] >= 5:
                break
            time.sleep(0.01)

        assert running_data["state"] == "running"
        assert running_data["frame_count"] >= 5
        assert running_data["last_frame_timestamp"] is not None
        assert running_data["error"] is None
        assert "frame" not in running_data
        assert "image" not in running_data

        # Stop camera and verify clean hardware release
        stop_resp = client.post("/camera/stop")
        assert stop_resp.status_code == 200
        stopped = stop_resp.json()
        assert stopped["state"] == "stopped"
        assert stopped["running"] is False
        assert stopped["error"] is None
        assert backend.handles[0].release_calls == 1


def test_camera_start_without_body_uses_default_settings() -> None:
    backend = SimulatedBackend()
    client, _ = _build_test_app(backend)

    with client:
        start_resp = client.post("/camera/start")
        assert start_resp.status_code == 200
        data = start_resp.json()
        assert data["state"] == "running"
        assert data["device"] == 0
        assert data["configured_width"] == 640
        assert data["configured_height"] == 480

        stop_resp = client.post("/camera/stop")
        assert stop_resp.status_code == 200


def test_camera_start_returns_503_on_open_error_without_crashing() -> None:
    backend = SimulatedBackend(fail_error=CameraOpenError("Camera device 0 is not available"))
    client, _ = _build_test_app(backend)

    with client:
        start_resp = client.post("/camera/start")
        assert start_resp.status_code == 503
        err_data = start_resp.json()
        assert err_data["state"] == "error"
        assert err_data["running"] is False
        assert "not available" in err_data["error"]

        # Status endpoint reflects error state and service stays healthy
        status_resp = client.get("/camera/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["state"] == "error"

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"


def test_app_lifespan_shutdown_releases_active_camera() -> None:
    backend = SimulatedBackend()
    client, _ = _build_test_app(backend)

    with client:
        resp = client.post("/camera/start")
        assert resp.status_code == 200
        assert backend.handles[0].release_calls == 0

    # Exiting the TestClient triggers FastAPI lifespan shutdown -> hardware released
    assert backend.handles[0].release_calls == 1
