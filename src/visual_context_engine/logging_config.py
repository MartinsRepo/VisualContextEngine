"""Central logging configuration."""

import logging


def configure_logging(level: str) -> None:
    """Configure consistent console logging for the application."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
