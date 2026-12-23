"""Transition-based temporal event detection (M5).

Detects discrete visual transitions (such as blink events and mouth-opening
episodes) using hysteresis state machines driven by capture monotonic
timestamps — never counting every frame above a threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from visual_context_engine.features.face_features import FaceFeatureSnapshot


class TemporalEventType(StrEnum):
    """Supported transition-based temporal event categories."""

    BLINK = "blink"
    MOUTH_OPEN = "mouth_open"


@dataclass(frozen=True, slots=True)
class TemporalEvent:
    """Single discrete temporal event detected from feature state transitions."""

    event_type: TemporalEventType
    start_timestamp: datetime
    end_timestamp: datetime
    start_monotonic: float
    end_monotonic: float
    duration_ms: float
    start_sequence: int
    end_sequence: int
    peak_value: float
    confidence: float


@dataclass(frozen=True, slots=True)
class EventDetectorConfig:
    """Hysteresis thresholds and duration bounds for transition event detection."""

    blink_enter_score: float = 0.55
    blink_exit_score: float = 0.35
    blink_min_duration_ms: float = 30.0
    blink_max_duration_ms: float = 800.0

    mouth_open_enter_score: float = 0.25
    mouth_open_exit_score: float = 0.15
    mouth_open_min_duration_ms: float = 80.0

    max_sample_gap_seconds: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.blink_exit_score < self.blink_enter_score <= 1.0:
            raise ValueError("Require 0 <= blink_exit_score < blink_enter_score <= 1")
        if (
            self.blink_min_duration_ms < 0
            or self.blink_max_duration_ms <= self.blink_min_duration_ms
        ):
            raise ValueError("Invalid blink duration bounds")
        if not 0.0 <= self.mouth_open_exit_score < self.mouth_open_enter_score <= 1.0:
            raise ValueError("Require 0 <= mouth_open_exit_score < mouth_open_enter_score <= 1")
        if self.mouth_open_min_duration_ms < 0:
            raise ValueError("mouth_open_min_duration_ms must be non-negative")
        if self.max_sample_gap_seconds <= 0:
            raise ValueError("max_sample_gap_seconds must be positive")


@dataclass(slots=True)
class _ActiveTransition:
    """Mutable state tracking an in-progress state transition."""

    start_timestamp: datetime
    start_monotonic: float
    start_sequence: int
    peak_value: float
    peak_quality: float


def _blink_signal(snapshot: FaceFeatureSnapshot) -> float | None:
    """Extract a normalized [0, 1] blink-closure signal from a feature snapshot."""
    eyes = snapshot.eyes
    if eyes is None:
        return None
    scores = [s for s in (eyes.left_blink_score, eyes.right_blink_score) if s is not None]
    if scores:
        return max(0.0, min(1.0, sum(scores) / len(scores)))
    return 1.0 if eyes.eyes_closed_indicator else 0.0


def _mouth_open_signal(snapshot: FaceFeatureSnapshot) -> float | None:
    """Extract a normalized [0, 1] mouth-opening signal from a feature snapshot."""
    mouth = snapshot.mouth
    if mouth is None:
        return None
    candidates = [v for v in (mouth.jaw_open_score, mouth.mouth_aperture) if v is not None]
    if candidates:
        return max(0.0, min(1.0, max(candidates)))
    return 1.0 if mouth.mouth_open_indicator else 0.0


class TransitionEventDetector:
    """Stateful transition detector for blinks and mouth-open episodes.

    Uses capture timestamps exclusively, aborts in-progress transitions across
    timestamp gaps or missing-face frames, and resets cleanly between sessions.
    """

    def __init__(self, config: EventDetectorConfig | None = None) -> None:
        self._config = config or EventDetectorConfig()
        self._last_monotonic: float | None = None
        self._active_blink: _ActiveTransition | None = None
        self._active_mouth_open: _ActiveTransition | None = None

    @property
    def config(self) -> EventDetectorConfig:
        return self._config

    def reset(self) -> None:
        """Clear all in-progress transitions and timestamp tracking."""
        self._last_monotonic = None
        self._active_blink = None
        self._active_mouth_open = None

    def _abort_pending(self) -> None:
        self._active_blink = None
        self._active_mouth_open = None

    def process(self, snapshot: FaceFeatureSnapshot) -> list[TemporalEvent]:
        """Process a chronological feature snapshot and return any completed events."""
        if self._last_monotonic is not None:
            dt = snapshot.monotonic_ts - self._last_monotonic
            if dt <= 0:
                # Ignore duplicate or out-of-order capture timestamps
                return []
            if dt > self._config.max_sample_gap_seconds:
                self._abort_pending()

        self._last_monotonic = snapshot.monotonic_ts

        if not snapshot.face_present:
            self._abort_pending()
            return []

        emitted: list[TemporalEvent] = []
        quality = snapshot.quality.quality_score

        # 1. Transition-based blink detector (OPEN -> CLOSED -> OPEN)
        blink_val = _blink_signal(snapshot)
        if blink_val is None:
            self._active_blink = None
        elif self._active_blink is None:
            if blink_val >= self._config.blink_enter_score:
                self._active_blink = _ActiveTransition(
                    start_timestamp=snapshot.captured_at,
                    start_monotonic=snapshot.monotonic_ts,
                    start_sequence=snapshot.frame_sequence,
                    peak_value=blink_val,
                    peak_quality=quality,
                )
        else:
            self._active_blink.peak_value = max(self._active_blink.peak_value, blink_val)
            self._active_blink.peak_quality = max(self._active_blink.peak_quality, quality)
            duration_ms = (snapshot.monotonic_ts - self._active_blink.start_monotonic) * 1000.0

            if blink_val <= self._config.blink_exit_score:
                if (
                    self._config.blink_min_duration_ms
                    <= duration_ms
                    <= self._config.blink_max_duration_ms
                ):
                    confidence = round(
                        min(
                            1.0,
                            0.5 * self._active_blink.peak_value
                            + 0.5 * self._active_blink.peak_quality,
                        ),
                        4,
                    )
                    emitted.append(
                        TemporalEvent(
                            event_type=TemporalEventType.BLINK,
                            start_timestamp=self._active_blink.start_timestamp,
                            end_timestamp=snapshot.captured_at,
                            start_monotonic=self._active_blink.start_monotonic,
                            end_monotonic=snapshot.monotonic_ts,
                            duration_ms=round(duration_ms, 2),
                            start_sequence=self._active_blink.start_sequence,
                            end_sequence=snapshot.frame_sequence,
                            peak_value=round(self._active_blink.peak_value, 4),
                            confidence=confidence,
                        )
                    )
                self._active_blink = None
            elif duration_ms > self._config.blink_max_duration_ms:
                # Prolonged eye closure is no longer a short blink; wait for reopen cleanly
                pass

        # 2. Transition-based mouth-open detector (CLOSED -> OPEN -> CLOSED)
        mouth_val = _mouth_open_signal(snapshot)
        if mouth_val is None:
            self._active_mouth_open = None
        elif self._active_mouth_open is None:
            if mouth_val >= self._config.mouth_open_enter_score:
                self._active_mouth_open = _ActiveTransition(
                    start_timestamp=snapshot.captured_at,
                    start_monotonic=snapshot.monotonic_ts,
                    start_sequence=snapshot.frame_sequence,
                    peak_value=mouth_val,
                    peak_quality=quality,
                )
        else:
            self._active_mouth_open.peak_value = max(self._active_mouth_open.peak_value, mouth_val)
            self._active_mouth_open.peak_quality = max(
                self._active_mouth_open.peak_quality, quality
            )
            if mouth_val <= self._config.mouth_open_exit_score:
                duration_ms = (
                    snapshot.monotonic_ts - self._active_mouth_open.start_monotonic
                ) * 1000.0
                if duration_ms >= self._config.mouth_open_min_duration_ms:
                    confidence = round(
                        min(
                            1.0,
                            0.5 * self._active_mouth_open.peak_value
                            + 0.5 * self._active_mouth_open.peak_quality,
                        ),
                        4,
                    )
                    emitted.append(
                        TemporalEvent(
                            event_type=TemporalEventType.MOUTH_OPEN,
                            start_timestamp=self._active_mouth_open.start_timestamp,
                            end_timestamp=snapshot.captured_at,
                            start_monotonic=self._active_mouth_open.start_monotonic,
                            end_monotonic=snapshot.monotonic_ts,
                            duration_ms=round(duration_ms, 2),
                            start_sequence=self._active_mouth_open.start_sequence,
                            end_sequence=snapshot.frame_sequence,
                            peak_value=round(self._active_mouth_open.peak_value, 4),
                            confidence=confidence,
                        )
                    )
                self._active_mouth_open = None

        return emitted
