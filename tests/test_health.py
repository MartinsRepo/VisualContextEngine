"""Tests for the health endpoint."""

from fastapi.testclient import TestClient

from visual_context_engine.config import Settings
from visual_context_engine.main import create_app


def test_health_endpoint_returns_service_status() -> None:
    app = create_app(
        Settings(
            service_name="test-service",
            environment="test",
            log_level="WARNING",
        )
    )
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "test-service",
        "version": "0.1.0",
    }
