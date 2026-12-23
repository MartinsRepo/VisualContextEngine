"""Bounded, session-scoped temporal feature analyzer (M5).

Maintains a bounded rolling window of FaceFeatureSnapshots and detected
TemporalEvents driven strictly by capture timestamps (never API polling time),
producing head-motion, eye/blink, and mouth-movement summaries.
"""

from __future__ import annotations

import math
import threading
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime

from visual_context_engine.features.face_features import (
    FEATURE_SCHEMA_VERSION,
    FaceFeatureSnapshot,
)
from visual_context_engine.temporal.event_detector import (
    EventDetectorConfig,
    TemporalEvent,
    TemporalEventType,
    TransitionEventDetector,
)


@dataclass(frozen=True, slots=True)
class TemporalAnalyzerConfig:
    """Bounds and parameters for session-scoped temporal analysis."""

    window_seconds: float = 30.0
    max_samples: int = 600
    max_events: int = 200
    max_sample_gap_seconds: float = 1.0

    def __post_init__(self) -> None:
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if self.max_samples <= 0:
            raise ValueError("max_samples must be positive")
        if self.max_events <= 0:
            raise ValueError("max_events must be positive")
        if self.max_sample_gap_seconds <= 0:
            raise ValueError("max_sample_gap_seconds must be positive")


@dataclass(frozen=True, slots=True)
class HeadMotionSummary:
    """Windowed geometric head-pose statistics and movement speed."""

    sample_count: int
    mean_yaw_deg: float | None = None
    mean_pitch_deg: float | None = None
    mean_roll_deg: float | None = None
    yaw_range_deg: float | None = None
    pitch_range_deg: float | None = None
    roll_range_deg: float | None = None
    yaw_delta_deg: float | None = None
    pitch_delta_deg: float | None = None
    roll_delta_deg: float | None = None
    mean_angular_speed_deg_per_sec: float | None = None
    frontal_ratio: float | None = None


@dataclass(frozen=True, slots=True)
class EyeTemporalSummary:
    """Windowed eye aperture, blink transitions, and dominant approximate gaze."""

    sample_count: int
    mean_aperture: float | None = None
    eyes_closed_ratio: float | None = None
    blink_count: int = 0
    blink_rate_per_min: float | None = None
    dominant_gaze_direction: str | None = None


@dataclass(frozen=True, slots=True)
class MouthMovementSummary:
    """Windowed mouth-opening statistics and mouth-open transition counts."""

    sample_count: int
    mean_aperture: float | None = None
    max_aperture: float | None = None
    aperture_range: float | None = None
    mean_jaw_open_score: float | None = None
    mouth_open_ratio: float | None = None
    mouth_open_event_count: int = 0


@dataclass(frozen=True, slots=True)
class TemporalSummary:
    """Complete bounded temporal summary and transition events for a window."""

    schema_version: str
    window_seconds: float
    observed_span_seconds: float
    sample_count: int
    face_present_samples: int
    missing_face_samples: int
    face_present_ratio: float
    timestamp_gap_count: int
    oldest_captured_at: datetime | None
    latest_captured_at: datetime | None
    head_motion: HeadMotionSummary
    eye_summary: EyeTemporalSummary
    mouth_movement: MouthMovementSummary
    recent_events: tuple[TemporalEvent, ...] = ()


def _mean_or_none(values: list[float], digits: int = 4) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), digits)


def _range_or_none(values: list[float], digits: int = 4) -> float | None:
    if not values:
        return None
    return round(max(values) - min(values), digits)


class TemporalAnalyzer:
    """Thread-safe bounded temporal window and transition-event aggregator."""

    def __init__(
        self,
        config: TemporalAnalyzerConfig | None = None,
        event_detector: TransitionEventDetector | None = None,
    ) -> None:
        self._config = config or TemporalAnalyzerConfig()
        self._detector = event_detector or TransitionEventDetector(
            config=EventDetectorConfig(
                max_sample_gap_seconds=self._config.max_sample_gap_seconds,
            )
        )
        self._lock = threading.Lock()
        self._samples: deque[FaceFeatureSnapshot] = deque(maxlen=self._config.max_samples)
        self._events: deque[TemporalEvent] = deque(maxlen=self._config.max_events)

    @property
    def config(self) -> TemporalAnalyzerConfig:
        return self._config

    @property
    def sample_count(self) -> int:
        with self._lock:
            return len(self._samples)

    @property
    def event_count(self) -> int:
        with self._lock:
            return len(self._events)

    def reset(self) -> None:
        """Clear all stored samples, events, and in-progress transition state."""
        with self._lock:
            self._samples.clear()
            self._events.clear()
            self._detector.reset()

    def abort_pending_transitions(self) -> None:
        """Abort in-progress event transitions without clearing session history (e.g. on pause)."""
        with self._lock:
            self._detector.reset()

    def ingest(self, snapshot: FaceFeatureSnapshot) -> list[TemporalEvent]:
        """Store a new snapshot, prune expired entries, and run event detection."""
        with self._lock:
            if self._samples and snapshot.monotonic_ts <= self._samples[-1].monotonic_ts:
                # Guard against duplicate or non-monotonic timestamps
                return []

            self._samples.append(snapshot)
            emitted = self._detector.process(snapshot)
            for event in emitted:
                self._events.append(event)

            cutoff = snapshot.monotonic_ts - self._config.window_seconds
            while self._samples and self._samples[0].monotonic_ts < cutoff:
                self._samples.popleft()
            while self._events and self._events[0].end_monotonic < cutoff:
                self._events.popleft()

            return emitted

    def get_recent_events(
        self,
        *,
        window_seconds: float | None = None,
        limit: int = 50,
    ) -> list[TemporalEvent]:
        """Return bounded recent transition events within the requested window."""
        if limit <= 0:
            return []
        with self._lock:
            if not self._samples:
                return []
            latest_mono = self._samples[-1].monotonic_ts
            effective_window = min(
                window_seconds if window_seconds is not None else self._config.window_seconds,
                self._config.window_seconds,
            )
            cutoff = latest_mono - effective_window
            matched = [ev for ev in self._events if ev.end_monotonic >= cutoff]
            return matched[-limit:]

    def summarize(
        self,
        *,
        window_seconds: float | None = None,
        max_events: int = 50,
    ) -> TemporalSummary:
        """Compute windowed aggregates and transition events using capture timestamps."""
        effective_window = (
            min(window_seconds, self._config.window_seconds)
            if window_seconds is not None
            else self._config.window_seconds
        )
        if effective_window <= 0:
            raise ValueError("window_seconds must be positive")
        if max_events < 0:
            raise ValueError("max_events must be non-negative")

        with self._lock:
            if not self._samples:
                return TemporalSummary(
                    schema_version=FEATURE_SCHEMA_VERSION,
                    window_seconds=effective_window,
                    observed_span_seconds=0.0,
                    sample_count=0,
                    face_present_samples=0,
                    missing_face_samples=0,
                    face_present_ratio=0.0,
                    timestamp_gap_count=0,
                    oldest_captured_at=None,
                    latest_captured_at=None,
                    head_motion=HeadMotionSummary(sample_count=0),
                    eye_summary=EyeTemporalSummary(sample_count=0),
                    mouth_movement=MouthMovementSummary(sample_count=0),
                    recent_events=(),
                )

            latest_mono = self._samples[-1].monotonic_ts
            cutoff = latest_mono - effective_window
            window_samples = [s for s in self._samples if s.monotonic_ts >= cutoff]
            window_events = [ev for ev in self._events if ev.end_monotonic >= cutoff]

        return self._compute_summary(
            samples=window_samples,
            events=window_events,
            window_seconds=effective_window,
            max_events=max_events,
        )

    def _compute_summary(
        self,
        *,
        samples: list[FaceFeatureSnapshot],
        events: list[TemporalEvent],
        window_seconds: float,
        max_events: int,
    ) -> TemporalSummary:
        total = len(samples)
        face_samples = [s for s in samples if s.face_present]
        face_count = len(face_samples)
        missing_count = total - face_count
        observed_span = (
            round(max(0.0, samples[-1].monotonic_ts - samples[0].monotonic_ts), 3)
            if total >= 2
            else 0.0
        )

        # Count timestamp gaps across all samples in window
        gap_count = 0
        for prev, curr in zip(samples, samples[1:], strict=False):
            if (curr.monotonic_ts - prev.monotonic_ts) > self._config.max_sample_gap_seconds:
                gap_count += 1

        # Head motion summary
        pose_samples = [s for s in face_samples if s.head_pose is not None]
        yaws = [s.head_pose.yaw_deg for s in pose_samples if s.head_pose is not None]
        pitches = [s.head_pose.pitch_deg for s in pose_samples if s.head_pose is not None]
        rolls = [s.head_pose.roll_deg for s in pose_samples if s.head_pose is not None]
        frontal_hits = sum(
            1 for s in pose_samples if s.head_pose is not None and s.head_pose.is_frontal
        )

        angular_speeds: list[float] = []
        for prev, curr in zip(pose_samples, pose_samples[1:], strict=False):
            dt = curr.monotonic_ts - prev.monotonic_ts
            if (
                0.0 < dt <= self._config.max_sample_gap_seconds
                and prev.head_pose is not None
                and curr.head_pose is not None
            ):
                d_yaw = curr.head_pose.yaw_deg - prev.head_pose.yaw_deg
                d_pitch = curr.head_pose.pitch_deg - prev.head_pose.pitch_deg
                d_roll = curr.head_pose.roll_deg - prev.head_pose.roll_deg
                delta_norm = math.sqrt(d_yaw * d_yaw + d_pitch * d_pitch + d_roll * d_roll)
                angular_speeds.append(delta_norm / dt)

        head_motion = HeadMotionSummary(
            sample_count=len(pose_samples),
            mean_yaw_deg=_mean_or_none(yaws, 2),
            mean_pitch_deg=_mean_or_none(pitches, 2),
            mean_roll_deg=_mean_or_none(rolls, 2),
            yaw_range_deg=_range_or_none(yaws, 2),
            pitch_range_deg=_range_or_none(pitches, 2),
            roll_range_deg=_range_or_none(rolls, 2),
            yaw_delta_deg=round(yaws[-1] - yaws[0], 2) if len(yaws) >= 2 else None,
            pitch_delta_deg=round(pitches[-1] - pitches[0], 2) if len(pitches) >= 2 else None,
            roll_delta_deg=round(rolls[-1] - rolls[0], 2) if len(rolls) >= 2 else None,
            mean_angular_speed_deg_per_sec=_mean_or_none(angular_speeds, 2),
            frontal_ratio=round(frontal_hits / len(pose_samples), 4) if pose_samples else None,
        )

        # Eye & blink temporal summary
        eye_samples = [s for s in face_samples if s.eyes is not None]
        eye_apertures = [
            s.eyes.mean_aperture
            for s in eye_samples
            if s.eyes is not None and s.eyes.mean_aperture is not None
        ]
        eyes_closed_hits = sum(
            1 for s in eye_samples if s.eyes is not None and s.eyes.eyes_closed_indicator
        )
        gaze_labels = [
            s.eyes.gaze_estimate.direction_label
            for s in eye_samples
            if s.eyes is not None and s.eyes.gaze_estimate.direction_label != "unavailable"
        ]
        dominant_gaze = Counter(gaze_labels).most_common(1)[0][0] if gaze_labels else None

        blink_events = [ev for ev in events if ev.event_type == TemporalEventType.BLINK]
        blink_count = len(blink_events)
        # Compute continuous face-present duration (excluding gaps) for blink rate
        contiguous_face_seconds = 0.0
        for prev, curr in zip(face_samples, face_samples[1:], strict=False):
            dt = curr.monotonic_ts - prev.monotonic_ts
            if 0.0 < dt <= self._config.max_sample_gap_seconds:
                contiguous_face_seconds += dt
        blink_rate = (
            round(blink_count * 60.0 / contiguous_face_seconds, 2)
            if contiguous_face_seconds >= 1.0
            else None
        )

        eye_summary = EyeTemporalSummary(
            sample_count=len(eye_samples),
            mean_aperture=_mean_or_none(eye_apertures, 4),
            eyes_closed_ratio=(
                round(eyes_closed_hits / len(eye_samples), 4) if eye_samples else None
            ),
            blink_count=blink_count,
            blink_rate_per_min=blink_rate,
            dominant_gaze_direction=dominant_gaze,
        )

        # Mouth movement temporal summary
        mouth_samples = [s for s in face_samples if s.mouth is not None]
        mouth_apertures = [
            s.mouth.mouth_aperture
            for s in mouth_samples
            if s.mouth is not None and s.mouth.mouth_aperture is not None
        ]
        jaw_scores = [
            s.mouth.jaw_open_score
            for s in mouth_samples
            if s.mouth is not None and s.mouth.jaw_open_score is not None
        ]
        mouth_open_hits = sum(
            1 for s in mouth_samples if s.mouth is not None and s.mouth.mouth_open_indicator
        )
        mouth_events = [ev for ev in events if ev.event_type == TemporalEventType.MOUTH_OPEN]

        mouth_movement = MouthMovementSummary(
            sample_count=len(mouth_samples),
            mean_aperture=_mean_or_none(mouth_apertures, 4),
            max_aperture=round(max(mouth_apertures), 4) if mouth_apertures else None,
            aperture_range=_range_or_none(mouth_apertures, 4),
            mean_jaw_open_score=_mean_or_none(jaw_scores, 4),
            mouth_open_ratio=(
                round(mouth_open_hits / len(mouth_samples), 4) if mouth_samples else None
            ),
            mouth_open_event_count=len(mouth_events),
        )

        bounded_events = tuple(events[-max_events:]) if max_events > 0 else ()

        return TemporalSummary(
            schema_version=FEATURE_SCHEMA_VERSION,
            window_seconds=window_seconds,
            observed_span_seconds=observed_span,
            sample_count=total,
            face_present_samples=face_count,
            missing_face_samples=missing_count,
            face_present_ratio=round(face_count / total, 4) if total > 0 else 0.0,
            timestamp_gap_count=gap_count,
            oldest_captured_at=samples[0].captured_at if total > 0 else None,
            latest_captured_at=samples[-1].captured_at if total > 0 else None,
            head_motion=head_motion,
            eye_summary=eye_summary,
            mouth_movement=mouth_movement,
            recent_events=bounded_events,
        )
