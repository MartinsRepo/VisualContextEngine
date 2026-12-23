"""Deterministic unit tests for M5 temporal analysis and transition-based event detection."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from visual_context_engine.features import (
    FEATURE_SCHEMA_VERSION,
    EyeFeatures,
    FaceFeatureQuality,
    FaceFeatureSnapshot,
    GazeDirectionEstimate,
    HeadPoseFeatures,
    MouthFeatures,
)
from visual_context_engine.temporal import (
    EventDetectorConfig,
    TemporalAnalyzer,
    TemporalAnalyzerConfig,
    TemporalEventType,
    TransitionEventDetector,
)

BASE_TIME = datetime(2026, 12, 23, 20, 0, 0, tzinfo=UTC)


def _make_snapshot(
    *,
    seq: int,
    t_sec: float,
    face_present: bool = True,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    blink_score: float = 0.05,
    eye_aperture: float = 0.85,
    gaze_dir: str = "center",
    jaw_open: float = 0.04,
    mouth_aperture: float = 0.05,
) -> FaceFeatureSnapshot:
    captured_at = BASE_TIME + timedelta(seconds=t_sec)
    if not face_present:
        return FaceFeatureSnapshot(
            schema_version=FEATURE_SCHEMA_VERSION,
            frame_sequence=seq,
            captured_at=captured_at,
            monotonic_ts=t_sec,
            face_present=False,
            face_count=0,
            head_pose=None,
            eyes=None,
            mouth=None,
            selected_blendshapes={},
            quality=FaceFeatureQuality(0, False, False, False, None, 0.0),
        )

    is_frontal = abs(yaw_deg) < 15.0 and abs(pitch_deg) < 15.0
    return FaceFeatureSnapshot(
        schema_version=FEATURE_SCHEMA_VERSION,
        frame_sequence=seq,
        captured_at=captured_at,
        monotonic_ts=t_sec,
        face_present=True,
        face_count=1,
        head_pose=HeadPoseFeatures(
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            source="transformation_matrix",
            orientation_label="center" if is_frontal else "turned_left",
            is_frontal=is_frontal,
        ),
        eyes=EyeFeatures(
            left_ear=0.30 if blink_score < 0.5 else 0.08,
            right_ear=0.30 if blink_score < 0.5 else 0.08,
            mean_ear=0.30 if blink_score < 0.5 else 0.08,
            left_aperture=eye_aperture,
            right_aperture=eye_aperture,
            mean_aperture=eye_aperture,
            left_blink_score=blink_score,
            right_blink_score=blink_score,
            eyes_closed_indicator=blink_score >= 0.55,
            gaze_estimate=GazeDirectionEstimate(
                horizontal=0.0,
                vertical=0.0,
                direction_label=gaze_dir,  # type: ignore[arg-type]
                method="iris_and_blendshapes",
                is_approximate=True,
            ),
        ),
        mouth=MouthFeatures(
            mar=mouth_aperture * 0.6,
            mouth_aperture=mouth_aperture,
            mouth_width_ratio=0.45,
            jaw_open_score=jaw_open,
            lip_corner_pull_score=0.0,
            lip_pucker_score=0.0,
            mouth_open_indicator=jaw_open >= 0.25 or mouth_aperture >= 0.25,
        ),
        selected_blendshapes={"eyeBlinkLeft": blink_score, "jawOpen": jaw_open},
        quality=FaceFeatureQuality(478, True, True, True, 0.2, 0.95),
    )


def test_blink_detector_counts_transitions_not_frames_above_threshold() -> None:
    detector = TransitionEventDetector(EventDetectorConfig())

    # 1 open frame, then 5 consecutive closed frames above threshold, then 1 open frame
    scores = [0.05, 0.70, 0.85, 0.92, 0.80, 0.65, 0.10]
    emitted = []
    for idx, score in enumerate(scores, start=1):
        snap = _make_snapshot(seq=idx, t_sec=1.0 + idx * 0.05, blink_score=score)
        emitted.extend(detector.process(snap))

    # Must emit EXACTLY ONE blink event despite 5 consecutive frames above threshold
    assert len(emitted) == 1
    ev = emitted[0]
    assert ev.event_type == TemporalEventType.BLINK
    assert ev.start_sequence == 2
    assert ev.end_sequence == 7
    assert ev.duration_ms == pytest.approx(250.0, abs=0.5)
    assert ev.peak_value == pytest.approx(0.92, abs=0.001)
    assert 0.0 < ev.confidence <= 1.0


def test_blink_detector_hysteresis_and_prolonged_closure_filtering() -> None:
    detector = TransitionEventDetector(
        EventDetectorConfig(
            blink_enter_score=0.55,
            blink_exit_score=0.35,
            blink_min_duration_ms=30.0,
            blink_max_duration_ms=800.0,
        )
    )

    # Hysteresis: dipping to 0.45 (above exit 0.35) then back to 0.80 is still ONE blink
    hysteresis_scores = [0.10, 0.75, 0.45, 0.80, 0.20]
    events = []
    for idx, score in enumerate(hysteresis_scores, start=1):
        snap = _make_snapshot(seq=idx, t_sec=idx * 0.05, blink_score=score)
        events.extend(detector.process(snap))
    assert len(events) == 1

    # Prolonged closure (1.2s > 800ms max) must NOT be counted as a blink
    detector.reset()
    prolonged = [
        (1, 0.0, 0.10),
        (2, 0.1, 0.85),
        (3, 0.5, 0.90),
        (4, 0.9, 0.88),
        (5, 1.3, 0.10),  # 1200ms after t=0.1
    ]
    prolonged_events = []
    for seq, t_sec, score in prolonged:
        prolonged_events.extend(
            detector.process(_make_snapshot(seq=seq, t_sec=t_sec, blink_score=score))
        )
    assert prolonged_events == []


def test_mouth_open_transition_detection() -> None:
    detector = TransitionEventDetector()
    jaw_scores = [0.03, 0.35, 0.62, 0.45, 0.08]
    events = []
    for idx, jaw in enumerate(jaw_scores, start=1):
        snap = _make_snapshot(
            seq=idx,
            t_sec=idx * 0.1,
            jaw_open=jaw,
            mouth_aperture=jaw,
        )
        events.extend(detector.process(snap))

    assert len(events) == 1
    assert events[0].event_type == TemporalEventType.MOUTH_OPEN
    assert events[0].duration_ms == pytest.approx(300.0, abs=0.5)
    assert events[0].peak_value == pytest.approx(0.62, abs=0.001)


def test_timestamp_gaps_and_missing_face_abort_pending_transitions() -> None:
    analyzer = TemporalAnalyzer(
        TemporalAnalyzerConfig(
            window_seconds=30.0,
            max_samples=100,
            max_events=50,
            max_sample_gap_seconds=1.0,
        )
    )

    # Start a blink at t=1.0, then encounter a 2.5s timestamp gap -> must NOT emit blink
    analyzer.ingest(_make_snapshot(seq=1, t_sec=0.9, blink_score=0.05, yaw_deg=0.0))
    analyzer.ingest(_make_snapshot(seq=2, t_sec=1.0, blink_score=0.85, yaw_deg=0.0))
    analyzer.ingest(_make_snapshot(seq=3, t_sec=3.5, blink_score=0.05, yaw_deg=30.0))

    # Start another blink at t=3.6, then face disappears at t=3.7, then reappears open at t=3.8
    analyzer.ingest(_make_snapshot(seq=4, t_sec=3.6, blink_score=0.85, yaw_deg=30.0))
    analyzer.ingest(_make_snapshot(seq=5, t_sec=3.7, face_present=False))
    analyzer.ingest(_make_snapshot(seq=6, t_sec=3.8, blink_score=0.05, yaw_deg=30.0))

    summary = analyzer.summarize()
    assert summary.sample_count == 6
    assert summary.face_present_samples == 5
    assert summary.missing_face_samples == 1
    assert summary.face_present_ratio == pytest.approx(5 / 6, abs=0.001)
    assert summary.timestamp_gap_count == 1
    assert summary.eye_summary.blink_count == 0
    assert summary.recent_events == ()
    # Contiguous head pairs had 0 deg change (the 30 deg jump happened across the 2.5s gap)
    assert summary.head_motion.mean_angular_speed_deg_per_sec == pytest.approx(0.0, abs=0.01)


def test_head_motion_mouth_summary_and_blink_rate() -> None:
    analyzer = TemporalAnalyzer(TemporalAnalyzerConfig(window_seconds=20.0))

    # 21 samples over 2.0 seconds (0.1s step): linear yaw ramp 0 -> 20 deg (10 deg/sec)
    # Two blinks at t=0.3..0.5 and t=1.2..1.4, one mouth-open at t=0.6..0.9
    for idx in range(21):
        t_sec = idx * 0.1
        yaw = idx * 1.0  # 10 deg/s
        blink = 0.85 if idx in (3, 4, 12, 13) else 0.05
        jaw = 0.50 if idx in (6, 7, 8) else 0.04
        analyzer.ingest(
            _make_snapshot(
                seq=idx + 1,
                t_sec=t_sec,
                yaw_deg=yaw,
                blink_score=blink,
                gaze_dir="left",
                jaw_open=jaw,
                mouth_aperture=jaw,
            )
        )

    summary = analyzer.summarize()
    assert summary.observed_span_seconds == pytest.approx(2.0, abs=0.01)
    assert summary.head_motion.yaw_range_deg == pytest.approx(20.0, abs=0.01)
    assert summary.head_motion.yaw_delta_deg == pytest.approx(20.0, abs=0.01)
    assert summary.head_motion.mean_angular_speed_deg_per_sec == pytest.approx(10.0, abs=0.05)

    assert summary.eye_summary.blink_count == 2
    # 2 blinks over 2.0s contiguous face duration = 60.0 blinks/min
    assert summary.eye_summary.blink_rate_per_min == pytest.approx(60.0, abs=0.1)
    assert summary.eye_summary.dominant_gaze_direction == "left"

    assert summary.mouth_movement.mouth_open_event_count == 1
    assert summary.mouth_movement.max_aperture == pytest.approx(0.50, abs=0.01)
    assert len(summary.recent_events) == 3

    # Bounded sub-window query returns only the second blink within last 1.0s
    short = analyzer.summarize(window_seconds=1.0, max_events=1)
    assert short.eye_summary.blink_count == 1
    assert len(short.recent_events) == 1


def test_bounded_window_pruning_and_session_reset_isolation() -> None:
    analyzer = TemporalAnalyzer(
        TemporalAnalyzerConfig(
            window_seconds=5.0,
            max_samples=10,
            max_events=5,
            max_sample_gap_seconds=1.0,
        )
    )

    # Feed 30 samples spanning 15 seconds (0.5s step) -> bounded by window (5s) and max_samples (10)
    for idx in range(30):
        analyzer.ingest(_make_snapshot(seq=idx + 1, t_sec=idx * 0.5, yaw_deg=float(idx)))

    assert analyzer.sample_count <= 10
    summary = analyzer.summarize()
    assert summary.observed_span_seconds <= 5.0 + 1e-6

    # Leave an in-progress blink open at end of session 1, then reset for session 2
    analyzer.ingest(_make_snapshot(seq=31, t_sec=15.0, blink_score=0.90))
    analyzer.reset()

    assert analyzer.sample_count == 0
    assert analyzer.event_count == 0
    empty = analyzer.summarize()
    assert empty.sample_count == 0
    assert empty.recent_events == ()

    # First open-eye sample of session 2 must NOT emit a blink from session 1
    emitted = analyzer.ingest(_make_snapshot(seq=1, t_sec=0.1, blink_score=0.05))
    assert emitted == []
    assert analyzer.summarize().eye_summary.blink_count == 0
