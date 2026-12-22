"""Tests for environment-based settings."""

from visual_context_engine.config import Settings


def test_settings_can_be_overridden_explicitly() -> None:
    settings = Settings(
        service_name="unit-test",
        environment="test",
        log_level="DEBUG",
    )

    assert settings.service_name == "unit-test"
    assert settings.environment == "test"
    assert settings.log_level == "DEBUG"


def test_settings_have_safe_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.service_name == "visual-context-engine"
    assert settings.environment == "development"
    assert settings.log_level == "INFO"
