"""Tests for environment-based settings."""

import pytest
from pydantic import ValidationError

from visual_context_engine.config import Settings


def test_settings_can_be_overridden_explicitly() -> None:
    settings = Settings(
        service_name="unit-test",
        environment="test",
        log_level="DEBUG",
        camera_device="/dev/video2",
        camera_width=1280,
        camera_height=720,
        camera_fps=15.0,
        frame_sampler_target_fps=5.0,
        api_host="0.0.0.0",
        api_port=9000,
        api_auth_token="secret-token",
        api_stale_sample_seconds=3.5,
    )

    assert settings.service_name == "unit-test"
    assert settings.environment == "test"
    assert settings.log_level == "DEBUG"
    assert settings.camera_device == "/dev/video2"
    assert settings.camera_width == 1280
    assert settings.camera_height == 720
    assert settings.camera_fps == 15.0
    assert settings.frame_sampler_target_fps == 5.0
    assert settings.api_host == "0.0.0.0"
    assert settings.api_port == 9000
    assert settings.api_auth_token == "secret-token"
    assert settings.api_stale_sample_seconds == 3.5


def test_settings_have_safe_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.service_name == "visual-context-engine"
    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.camera_device == 0
    assert settings.camera_width == 640
    assert settings.camera_height == 480
    assert settings.camera_fps == 30.0
    assert settings.camera_use_v4l2 is True
    assert settings.frame_sampler_target_fps == 10.0
    assert settings.vision_model_path == "models/face_landmarker.task"
    assert settings.vision_model_sha256 is None
    assert settings.vision_num_faces == 1
    assert settings.vision_output_blendshapes is True
    assert settings.vision_output_transformation_matrix is True
    assert settings.temporal_window_seconds == 30.0
    assert settings.temporal_max_samples == 600
    assert settings.temporal_max_events == 200
    assert settings.temporal_max_sample_gap_seconds == 1.0
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.api_auth_token is None
    assert settings.api_stale_sample_seconds == 2.0


def test_camera_device_string_digits_normalize_to_int() -> None:
    numeric = Settings(_env_file=None, camera_device="2")
    path = Settings(_env_file=None, camera_device=" /dev/video1 ")
    sha = Settings(_env_file=None, vision_model_sha256="  ABC123  ")
    empty_sha = Settings(_env_file=None, vision_model_sha256="   ")
    empty_tok = Settings(_env_file=None, api_auth_token="   ")

    assert numeric.camera_device == 2
    assert isinstance(numeric.camera_device, int)
    assert path.camera_device == "/dev/video1"
    assert sha.vision_model_sha256 == "abc123"
    assert empty_sha.vision_model_sha256 is None
    assert empty_tok.api_auth_token is None


def test_non_loopback_host_requires_auth_token() -> None:
    with pytest.raises(ValidationError, match="VCE_API_AUTH_TOKEN"):
        Settings(_env_file=None, api_host="0.0.0.0", api_auth_token=None)

    allowed = Settings(_env_file=None, api_host="0.0.0.0", api_auth_token="strong-local-token")
    assert allowed.api_host == "0.0.0.0"
    assert allowed.api_auth_token == "strong-local-token"

