"""Application settings loaded from environment variables."""

from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class Settings(BaseSettings):
    """Runtime configuration for the VisualContextEngine service."""

    model_config = SettingsConfigDict(
        env_prefix="VCE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    service_name: str = "visual-context-engine"
    environment: str = "development"
    log_level: str = "INFO"

    # Camera capture configuration (M2)
    camera_device: int | str = 0
    camera_width: int = Field(default=640, gt=0)
    camera_height: int = Field(default=480, gt=0)
    camera_fps: float = Field(default=30.0, gt=0)
    camera_use_v4l2: bool = True
    camera_max_consecutive_failures: int = Field(default=10, gt=0)
    camera_read_failure_backoff_seconds: float = Field(default=0.05, ge=0.0)
    camera_stop_timeout_seconds: float = Field(default=2.0, gt=0)

    # Downstream sampling target rate (consumed by M3 Face Landmarker)
    frame_sampler_target_fps: float = Field(default=10.0, gt=0)

    # MediaPipe Face Landmarker configuration (M3)
    vision_model_path: str = "models/face_landmarker.task"
    vision_model_sha256: str | None = None
    vision_num_faces: int = Field(default=1, ge=1, le=5)
    vision_min_face_detection_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    vision_min_face_presence_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    vision_min_tracking_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    vision_output_blendshapes: bool = True
    vision_output_transformation_matrix: bool = True
    vision_max_consecutive_failures: int = Field(default=10, gt=0)
    vision_poll_interval_seconds: float = Field(default=0.01, gt=0)
    vision_stop_timeout_seconds: float = Field(default=2.0, gt=0)

    # Temporal analysis & event detection configuration (M5)
    temporal_window_seconds: float = Field(default=30.0, gt=0)
    temporal_max_samples: int = Field(default=600, gt=0)
    temporal_max_events: int = Field(default=200, gt=0)
    temporal_max_sample_gap_seconds: float = Field(default=1.0, gt=0)

    # REST API networking, freshness, and authentication (M6)
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_auth_token: str | None = None
    api_stale_sample_seconds: float = Field(default=2.0, gt=0)

    @field_validator("camera_device", mode="before")
    @classmethod
    def _normalize_camera_device(cls, value: int | str) -> int | str:
        """Convert numeric device strings like '0' to int while keeping paths like '/dev/video0'."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.isdigit():
                return int(stripped)
            return stripped
        return value

    @field_validator("vision_model_sha256", mode="before")
    @classmethod
    def _normalize_sha256(cls, value: str | None) -> str | None:
        """Normalize empty SHA-256 env values to None and lowercase hex digests."""
        if value is None:
            return None
        stripped = value.strip().lower()
        return stripped or None

    @field_validator("api_auth_token", mode="before")
    @classmethod
    def _normalize_auth_token(cls, value: str | None) -> str | None:
        """Normalize empty auth token env values to None."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def _enforce_auth_for_non_loopback_host(self) -> "Settings":
        """Require API token authentication whenever binding beyond loopback."""
        normalized_host = self.api_host.strip().lower()
        if normalized_host not in LOOPBACK_HOSTS and not self.api_auth_token:
            raise ValueError(
                f"VCE_API_AUTH_TOKEN must be set when VCE_API_HOST='{self.api_host}' "
                "is reachable beyond loopback."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
