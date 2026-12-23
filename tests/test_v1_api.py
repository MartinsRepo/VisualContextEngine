"""Integration tests for M6 versioned /v1/sessions API, freshness semantics, auth, and OpenAPI."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from visual_context_engine.camera.capture import CameraConfig, CameraOpenError
from visual_context_engine.config import Settings
from visual_context_engine.main import create_app
from visual_context_engine.session.manager import SessionManager
from visual_context_engine.vision.face_landmarker import (
    DetectionData,
    FaceLandmarkerConfig,
    ModelInitializationError,
    NormalizedLandmarkPoint,
)


class FakeCamHandle:
    def __init__(self, *, pause_reads: threading.Event | None = None) -> None:
        self._opened = True
        self._pause_reads = pause_reads
        self.release_calls = 0

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, Any]:
        if self._pause_reads is not None:
            while self._pause_reads.is_set() and self._opened:
                time.sleep(0.005)
        time.sleep(0.003)
        if not self._opened:
            return False, None
        return True, np.zeros((240, 320, 3), dtype=np.uint8)

    def set(self, prop_id: int, value: float) -> bool:
        return True

    def get(self, prop_id: int) -> float:
        return 0.0

    def release(self) -> None:
        self.release_calls += 1
        self._opened = False


class FakeCamBackend:
    def __init__(
        self,
        *,
        open_error: Exception | None = None,
        pause_reads: threading.Event | None = None,
    ) -> None:
        self.open_error = open_error
        self.pause_reads = pause_reads
        self.handles: list[FakeCamHandle] = []

    def open(self, config: CameraConfig) -> FakeCamHandle:
        if self.open_error is not None:
            raise self.open_error
        handle = FakeCamHandle(pause_reads=self.pause_reads)
        self.handles.append(handle)
        return handle


class FakeVisionHandle:
    def __init__(self, *, face_present: bool = True) -> None:
        self.face_present = face_present
        self.close_calls = 0

    def detect_for_video(self, frame_bgr: Any, timestamp_ms: int) -> DetectionData:
        if not self.face_present:
            return DetectionData(face_present=False, face_count=0)
        return DetectionData(
            face_present=True,
            face_count=1,
            landmarks=tuple(NormalizedLandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(478)),
            blendshapes={"eyeBlinkLeft": 0.10, "eyeBlinkRight": 0.12, "jawOpen": 0.05},
            transformation_matrix=(
                (1.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ),
        )

    def close(self) -> None:
        self.close_calls += 1


class FakeVisionBackend:
    def __init__(
        self,
        *,
        init_error: Exception | None = None,
        face_present: bool = True,
    ) -> None:
        self.init_error = init_error
        self.face_present = face_present
        self.handles: list[FakeVisionHandle] = []

    def create(self, config: FaceLandmarkerConfig) -> FakeVisionHandle:
        if self.init_error is not None:
            raise self.init_error
        handle = FakeVisionHandle(face_present=self.face_present)
        self.handles.append(handle)
        return handle


def _make_client(
    *,
    cam_backend: FakeCamBackend | None = None,
    vis_backend: FakeVisionBackend | None = None,
    auth_token: str | None = None,
    stale_seconds: float = 2.0,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[TestClient, FakeCamBackend, FakeVisionBackend]:
    cam = cam_backend or FakeCamBackend()
    vis = vis_backend or FakeVisionBackend()
    settings = Settings(
        _env_file=None,
        service_name="test-vce-v1",
        environment="test",
        log_level="WARNING",
        frame_sampler_target_fps=100.0,
        vision_poll_interval_seconds=0.002,
        api_auth_token=auth_token,
        api_stale_sample_seconds=stale_seconds,
    )
    manager = SessionManager(
        settings=settings,
        backend=cam,
        vision_backend=vis,
        clock=clock,
    )
    return TestClient(create_app(settings=settings, session_manager=manager)), cam, vis


def test_v1_session_full_lifecycle_isolation_and_error_model() -> None:
    client, cam, vis = _make_client()

    with client:
        # No active session initially
        resp = client.get("/v1/sessions")
        assert resp.status_code == 200
        assert resp.json()["active_session"] is None

        # Create session (PAUSED by default)
        create_resp = client.post("/v1/sessions", json={"device": "/dev/video0"})
        assert create_resp.status_code == 201
        session = create_resp.json()
        sid = session["session_id"]
        assert sid.startswith("sess_")
        assert session["schema_version"] == "1.0"
        assert session["state"] == "paused"

        # Duplicate session creation returns 409 Conflict with structured error envelope
        dup_resp = client.post("/v1/sessions")
        assert dup_resp.status_code == 409
        assert dup_resp.json()["error"]["code"] == "session_already_active"

        # Querying latest features while PAUSED explicitly reports paused freshness
        paused_latest = client.get(f"/v1/sessions/{sid}/features/latest").json()
        assert paused_latest["session_id"] == sid
        assert paused_latest["analysis_state"] == "paused"
        assert paused_latest["freshness_status"] == "paused"
        assert paused_latest["is_fresh"] is False

        # Enable analysis within the SAME session
        enable_resp = client.post(f"/v1/sessions/{sid}/analysis", json={"enabled": True})
        assert enable_resp.status_code == 200
        assert enable_resp.json()["session_id"] == sid
        assert enable_resp.json()["state"] == "active"

        # Wait for a fresh sample
        deadline = time.monotonic() + 2.0
        latest: dict[str, Any] = {}
        while time.monotonic() < deadline:
            r = client.get(f"/v1/sessions/{sid}/features/latest")
            assert r.status_code == 200
            latest = r.json()
            if latest["is_fresh"]:
                break
            time.sleep(0.01)

        assert latest["session_id"] == sid
        assert latest["freshness_status"] == "fresh"
        assert latest["is_fresh"] is True
        assert latest["face_present"] is True
        assert latest["sample_age_seconds"] is not None
        assert latest["head_pose"]["is_frontal"] is True
        assert "landmarks" not in latest
        assert "frame" not in latest

        # Bounded history carries the exact session_id
        hist_resp = client.get(
            f"/v1/sessions/{sid}/features/history",
            params={"window_seconds": 10, "max_events": 5},
        )
        assert hist_resp.status_code == 200
        hist = hist_resp.json()
        assert hist["session_id"] == sid
        assert hist["sample_count"] >= 1
        assert hist["is_fresh"] is True

        # Pause keeps the SAME session_id and camera open
        pause_resp = client.post(f"/v1/sessions/{sid}/analysis", json={"enabled": False})
        assert pause_resp.status_code == 200
        assert pause_resp.json()["session_id"] == sid
        assert pause_resp.json()["state"] == "paused"
        assert pause_resp.json()["camera"]["running"] is True

        # Delete session releases hardware and invalidates session_id
        del_resp = client.delete(f"/v1/sessions/{sid}")
        assert del_resp.status_code == 200
        assert del_resp.json() == {
            "schema_version": "1.0",
            "session_id": sid,
            "state": "stopped",
            "closed": True,
        }
        assert cam.handles[0].release_calls == 1
        assert vis.handles[0].close_calls == 1

        # Old session_id is rejected with 404 session_not_found
        for method, path in (
            ("GET", f"/v1/sessions/{sid}"),
            ("GET", f"/v1/sessions/{sid}/features/latest"),
            ("GET", f"/v1/sessions/{sid}/features/history"),
            ("DELETE", f"/v1/sessions/{sid}"),
        ):
            r = client.request(method, path)
            assert r.status_code == 404
            assert r.json()["error"]["code"] == "session_not_found"

        # New session gets a distinct session_id and clean history (zero cross-session leakage)
        s2_resp = client.post("/v1/sessions")
        assert s2_resp.status_code == 201
        sid2 = s2_resp.json()["session_id"]
        assert sid2 != sid
        hist2 = client.get(f"/v1/sessions/{sid2}/features/history").json()
        assert hist2["sample_count"] == 0
        assert client.delete(f"/v1/sessions/{sid2}").status_code == 200


def test_v1_freshness_distinguishes_fresh_no_face_and_stale() -> None:
    pause_reads = threading.Event()
    current_time = [100.0]

    def fake_clock() -> float:
        return current_time[0]

    cam = FakeCamBackend(pause_reads=pause_reads)
    vis = FakeVisionBackend(face_present=False)
    client, _, _ = _make_client(
        cam_backend=cam,
        vis_backend=vis,
        stale_seconds=2.0,
        clock=fake_clock,
    )

    with client:
        sid = client.post("/v1/sessions", json={"start_analysis": True}).json()["session_id"]

        # Wait for first processed frame (no face) while clock is at 100.0
        deadline = time.monotonic() + 2.0
        latest: dict[str, Any] = {}
        while time.monotonic() < deadline:
            latest = client.get(f"/v1/sessions/{sid}/features/latest").json()
            if latest["frame_sequence"] is not None:
                break
            time.sleep(0.01)

        # Fresh data with no face is explicitly distinct from stale data
        assert latest["freshness_status"] == "fresh"
        assert latest["is_fresh"] is True
        assert latest["face_present"] is False

        # Freeze camera reads and advance monotonic clock past stale threshold (2.0s)
        pause_reads.set()
        time.sleep(0.02)
        current_time[0] = 105.0

        stale = client.get(f"/v1/sessions/{sid}/features/latest").json()
        assert stale["freshness_status"] == "stale"
        assert stale["is_fresh"] is False
        assert stale["sample_age_seconds"] >= 5.0

        pause_reads.clear()
        assert client.delete(f"/v1/sessions/{sid}").status_code == 200


def test_v1_session_creation_errors_and_camera_rollback() -> None:
    # Camera open failure -> 503 camera_open_failed
    client_cam_err, _, _ = _make_client(
        cam_backend=FakeCamBackend(open_error=CameraOpenError("Device /dev/video9 missing"))
    )
    with client_cam_err:
        resp = client_cam_err.post("/v1/sessions")
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "camera_open_failed"
        assert client_cam_err.get("/v1/sessions").json()["active_session"] is None

    # Model init failure during start_analysis=True -> 503 AND camera handle is rolled back
    client_vis_err, cam, _ = _make_client(
        vis_backend=FakeVisionBackend(init_error=ModelInitializationError("Missing .task model"))
    )
    with client_vis_err:
        resp = client_vis_err.post("/v1/sessions", json={"start_analysis": True})
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "model_initialization_failed"
        assert cam.handles[0].release_calls == 1
        assert client_vis_err.get("/v1/sessions").json()["active_session"] is None


def test_v1_token_authentication_protects_non_health_endpoints() -> None:
    secret = "vce-local-dev-secret-token"
    client, _, _ = _make_client(auth_token=secret)

    with client:
        # /health stays accessible without auth
        assert client.get("/health").status_code == 200

        # Non-health endpoints reject missing or wrong credentials with 401
        for path in ("/v1/sessions", "/camera/status", "/vision/status", "/features/latest"):
            unauth = client.get(path)
            assert unauth.status_code == 401
            assert unauth.json()["error"]["code"] == "unauthorized"
            assert unauth.headers.get("www-authenticate") == "Bearer"

            wrong = client.get(path, headers={"Authorization": "Bearer wrong-token"})
            assert wrong.status_code == 401

        # Valid Bearer token works
        ok_bearer = client.get("/v1/sessions", headers={"Authorization": f"Bearer {secret}"})
        assert ok_bearer.status_code == 200

        # Valid X-API-Key header also works
        ok_apikey = client.get("/v1/sessions", headers={"X-API-Key": secret})
        assert ok_apikey.status_code == 200


def test_openapi_schema_documents_v1_contract_and_security_schemes() -> None:
    client, _, _ = _make_client(auth_token="test-token")

    with client:
        spec = client.get("/openapi.json").json()
        paths = spec["paths"]
        expected_paths = {
            "/health",
            "/v1/sessions",
            "/v1/sessions/{session_id}",
            "/v1/sessions/{session_id}/analysis",
            "/v1/sessions/{session_id}/features/latest",
            "/v1/sessions/{session_id}/features/history",
        }
        assert expected_paths.issubset(paths.keys())
        security_schemes = spec["components"]["securitySchemes"]
        assert "HTTPBearer" in security_schemes
        assert "APIKeyHeader" in security_schemes
