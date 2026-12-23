"""Deterministic unit tests for M4 feature extraction with known synthetic inputs."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import pytest

from visual_context_engine.features import (
    FEATURE_SCHEMA_VERSION,
    FaceFeatureExtractor,
    extract_eye_features,
    extract_head_pose,
    extract_head_pose_from_landmarks,
    extract_head_pose_from_matrix,
    extract_mouth_features,
    select_blendshapes,
)
from visual_context_engine.vision.face_landmarker import (
    FaceLandmarkerOutput,
    NormalizedLandmarkPoint,
)


def _rotation_matrix_4x4(
    *,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
    scale: float = 1.0,
) -> tuple[tuple[float, ...], ...]:
    """Construct a known 4x4 transformation matrix matching our documented convention.

    Positive pitch_deg = looking upward, which corresponds to -pitch_deg around +X.
    """
    y = math.radians(yaw_deg)
    p = math.radians(-pitch_deg)
    r = math.radians(roll_deg)

    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]]
    )
    ry = np.array(
        [[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]]
    )
    rz = np.array(
        [[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]]
    )
    rot = (rz @ ry @ rx) * scale
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    return tuple(tuple(float(v) for v in row) for row in mat)


def _build_synthetic_landmarks(
    *,
    count: int = 478,
    eye_opening: float = 0.03,
    iris_dx: float = 0.0,
    iris_dy: float = 0.0,
    mouth_opening: float = 0.004,
    nose_dx: float = 0.0,
    eye_tilt_dy: float = 0.0,
) -> tuple[NormalizedLandmarkPoint, ...]:
    """Create a deterministic synthetic MediaPipe landmark array with known geometry."""
    pts = [NormalizedLandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(count)]

    # Head reference landmarks
    pts[10] = NormalizedLandmarkPoint(x=0.5, y=0.20, z=0.0)  # forehead
    pts[152] = NormalizedLandmarkPoint(x=0.5, y=0.80, z=0.0)  # chin
    pts[1] = NormalizedLandmarkPoint(x=0.5 + nose_dx, y=0.50, z=-0.05)  # nose tip

    # Subject's RIGHT eye (image left): width = 0.10 centered at (0.35, 0.40)
    r_y = 0.40 + eye_tilt_dy
    pts[33] = NormalizedLandmarkPoint(x=0.30, y=r_y, z=0.0)  # outer
    pts[133] = NormalizedLandmarkPoint(x=0.40, y=r_y, z=0.0)  # inner
    for upper, lower, x_pos in ((159, 145, 0.35), (158, 153, 0.365), (160, 144, 0.335)):
        pts[upper] = NormalizedLandmarkPoint(x=x_pos, y=r_y - eye_opening / 2.0, z=0.0)
        pts[lower] = NormalizedLandmarkPoint(x=x_pos, y=r_y + eye_opening / 2.0, z=0.0)

    # Subject's LEFT eye (image right): width = 0.10 centered at (0.65, 0.40)
    l_y = 0.40 - eye_tilt_dy
    pts[362] = NormalizedLandmarkPoint(x=0.60, y=l_y, z=0.0)  # inner
    pts[263] = NormalizedLandmarkPoint(x=0.70, y=l_y, z=0.0)  # outer
    for upper, lower, x_pos in ((386, 374, 0.65), (385, 380, 0.635), (387, 373, 0.665)):
        pts[upper] = NormalizedLandmarkPoint(x=x_pos, y=l_y - eye_opening / 2.0, z=0.0)
        pts[lower] = NormalizedLandmarkPoint(x=x_pos, y=l_y + eye_opening / 2.0, z=0.0)

    # Iris centers (present when count >= 478)
    if count >= 478:
        pts[468] = NormalizedLandmarkPoint(x=0.35 + iris_dx, y=r_y + iris_dy, z=0.0)
        pts[473] = NormalizedLandmarkPoint(x=0.65 + iris_dx, y=l_y + iris_dy, z=0.0)

    # Lips: width = 0.12 centered at (0.50, 0.65)
    pts[61] = NormalizedLandmarkPoint(x=0.44, y=0.65, z=0.0)  # right corner
    pts[291] = NormalizedLandmarkPoint(x=0.56, y=0.65, z=0.0)  # left corner
    for upper, lower, x_pos in ((13, 14, 0.50), (82, 87, 0.48), (312, 317, 0.52)):
        pts[upper] = NormalizedLandmarkPoint(x=x_pos, y=0.65 - mouth_opening / 2.0, z=0.0)
        pts[lower] = NormalizedLandmarkPoint(x=x_pos, y=0.65 + mouth_opening / 2.0, z=0.0)

    return tuple(pts)


def test_head_pose_from_known_rotation_matrices() -> None:
    frontal = extract_head_pose_from_matrix(_rotation_matrix_4x4())
    assert frontal is not None
    assert frontal.yaw_deg == pytest.approx(0.0, abs=0.01)
    assert frontal.pitch_deg == pytest.approx(0.0, abs=0.01)
    assert frontal.roll_deg == pytest.approx(0.0, abs=0.01)
    assert frontal.source == "transformation_matrix"
    assert frontal.orientation_label == "center"
    assert frontal.is_frontal is True

    left = extract_head_pose_from_matrix(_rotation_matrix_4x4(yaw_deg=25.0))
    assert left is not None
    assert left.yaw_deg == pytest.approx(25.0, abs=0.05)
    assert left.orientation_label == "turned_left"
    assert left.is_frontal is False

    right = extract_head_pose_from_matrix(_rotation_matrix_4x4(yaw_deg=-25.0))
    assert right is not None
    assert right.yaw_deg == pytest.approx(-25.0, abs=0.05)
    assert right.orientation_label == "turned_right"

    up = extract_head_pose_from_matrix(_rotation_matrix_4x4(pitch_deg=20.0))
    assert up is not None
    assert up.pitch_deg == pytest.approx(20.0, abs=0.05)
    assert up.orientation_label == "tilted_up"

    down = extract_head_pose_from_matrix(_rotation_matrix_4x4(pitch_deg=-20.0))
    assert down is not None
    assert down.pitch_deg == pytest.approx(-20.0, abs=0.05)
    assert down.orientation_label == "tilted_down"

    # Scaled rotation matrix produces identical angles
    scaled = extract_head_pose_from_matrix(
        _rotation_matrix_4x4(yaw_deg=12.0, pitch_deg=-8.0, roll_deg=18.0, scale=2.5)
    )
    assert scaled is not None
    assert scaled.yaw_deg == pytest.approx(12.0, abs=0.05)
    assert scaled.pitch_deg == pytest.approx(-8.0, abs=0.05)
    assert scaled.roll_deg == pytest.approx(18.0, abs=0.05)

    # Gimbal lock at +90 deg yaw handled cleanly without NaN
    gimbal = extract_head_pose_from_matrix(_rotation_matrix_4x4(yaw_deg=90.0))
    assert gimbal is not None
    assert gimbal.yaw_deg == pytest.approx(90.0, abs=0.1)


def test_head_pose_landmark_fallback_when_matrix_absent() -> None:
    centered = extract_head_pose(landmarks=_build_synthetic_landmarks(), transformation_matrix=None)
    assert centered is not None
    assert centered.source == "landmarks_fallback"
    assert centered.yaw_deg == pytest.approx(0.0, abs=0.1)
    assert centered.pitch_deg == pytest.approx(0.0, abs=0.1)
    assert centered.roll_deg == pytest.approx(0.0, abs=0.1)
    assert centered.is_frontal is True

    turned = extract_head_pose_from_landmarks(_build_synthetic_landmarks(nose_dx=0.08))
    assert turned is not None
    assert turned.yaw_deg > 15.0
    assert turned.orientation_label == "turned_left"

    tilted = extract_head_pose_from_landmarks(_build_synthetic_landmarks(eye_tilt_dy=0.05))
    assert tilted is not None
    assert tilted.roll_deg > 5.0


def test_eye_features_aperture_closed_detection_and_gaze_directions() -> None:
    # Open eyes: width=0.10, opening=0.03 -> exact EAR = 0.30
    open_lm = _build_synthetic_landmarks(eye_opening=0.03)
    open_eyes = extract_eye_features(
        landmarks=open_lm,
        blendshapes={"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.04},
    )
    assert open_eyes.left_ear == pytest.approx(0.30, abs=0.001)
    assert open_eyes.right_ear == pytest.approx(0.30, abs=0.001)
    assert open_eyes.mean_aperture == pytest.approx(0.8333, abs=0.002)
    assert open_eyes.eyes_closed_indicator is False
    assert open_eyes.gaze_estimate.is_approximate is True
    assert open_eyes.gaze_estimate.method == "iris_only"
    assert open_eyes.gaze_estimate.direction_label == "center"

    # Closed eyes: opening=0.006 -> EAR = 0.06 -> closed indicator True
    closed_lm = _build_synthetic_landmarks(eye_opening=0.006)
    closed_eyes = extract_eye_features(landmarks=closed_lm)
    assert closed_eyes.mean_ear == pytest.approx(0.06, abs=0.001)
    assert closed_eyes.eyes_closed_indicator is True

    # Gaze shifted toward subject's left (positive image x)
    gaze_left = extract_eye_features(landmarks=_build_synthetic_landmarks(iris_dx=0.025))
    assert gaze_left.gaze_estimate.horizontal == pytest.approx(0.5, abs=0.01)
    assert gaze_left.gaze_estimate.direction_label == "left"

    # Gaze shifted upward (negative image y)
    gaze_up = extract_eye_features(landmarks=_build_synthetic_landmarks(iris_dy=-0.01))
    assert gaze_up.gaze_estimate.vertical > 0.5
    assert gaze_up.gaze_estimate.direction_label == "up"

    # 468-landmark model without iris degrades cleanly to blendshapes_only
    lm_468 = _build_synthetic_landmarks(count=468)
    bs_gaze = extract_eye_features(
        landmarks=lm_468,
        blendshapes={
            "eyeLookOutRight": 0.8,
            "eyeLookInLeft": 0.8,
            "eyeLookOutLeft": 0.0,
            "eyeLookInRight": 0.0,
        },
    )
    assert bs_gaze.gaze_estimate.method == "blendshapes_only"
    assert bs_gaze.gaze_estimate.horizontal == pytest.approx(-0.8, abs=0.01)
    assert bs_gaze.gaze_estimate.direction_label == "right"

    # 468 landmarks with no blendshapes -> unavailable gaze
    no_gaze = extract_eye_features(landmarks=lm_468)
    assert no_gaze.gaze_estimate.method == "unavailable"
    assert no_gaze.gaze_estimate.direction_label == "unavailable"


def test_mouth_features_closed_and_open_geometry_and_blendshapes() -> None:
    # Closed mouth: width=0.12, opening=0.003 -> MAR = 0.025
    closed = extract_mouth_features(
        landmarks=_build_synthetic_landmarks(mouth_opening=0.003),
        blendshapes={"jawOpen": 0.02, "mouthPucker": 0.1},
    )
    assert closed.mar == pytest.approx(0.025, abs=0.001)
    assert closed.mouth_open_indicator is False
    # Inter-ocular outer distance = 0.70 - 0.30 = 0.40 -> ratio = 0.12 / 0.40 = 0.30
    assert closed.mouth_width_ratio == pytest.approx(0.30, abs=0.001)
    assert closed.lip_pucker_score == pytest.approx(0.1, abs=0.001)

    # Open mouth: width=0.12, opening=0.048 -> MAR = 0.40
    opened = extract_mouth_features(
        landmarks=_build_synthetic_landmarks(mouth_opening=0.048),
        blendshapes={"jawOpen": 0.65, "mouthSmileLeft": 0.4, "mouthSmileRight": 0.6},
    )
    assert opened.mar == pytest.approx(0.40, abs=0.001)
    assert opened.mouth_aperture is not None and opened.mouth_aperture > 0.5
    assert opened.mouth_open_indicator is True
    assert opened.jaw_open_score == pytest.approx(0.65, abs=0.001)
    assert opened.lip_corner_pull_score == pytest.approx(0.50, abs=0.001)


def test_face_feature_extractor_full_and_no_face_snapshots() -> None:
    extractor = FaceFeatureExtractor()
    now = datetime.now(UTC)

    # Full face output
    full_output = FaceLandmarkerOutput(
        frame_sequence=42,
        captured_at=now,
        monotonic_ts=12.5,
        processed_at=now,
        inference_time_ms=7.4,
        face_present=True,
        face_count=1,
        landmark_count=478,
        landmarks=_build_synthetic_landmarks(count=478),
        blendshapes={
            "_neutral": 0.99,
            "eyeBlinkLeft": 0.12,
            "eyeBlinkRight": 0.14,
            "jawOpen": 0.05,
            "unlistedCustomScore": 0.5,
        },
        transformation_matrix=_rotation_matrix_4x4(yaw_deg=5.0, pitch_deg=-3.0, roll_deg=1.0),
    )
    snap = extractor.extract(full_output)

    assert snap.schema_version == FEATURE_SCHEMA_VERSION
    assert snap.frame_sequence == 42
    assert snap.face_present is True
    assert snap.head_pose is not None and snap.head_pose.is_frontal is True
    assert snap.eyes is not None and snap.eyes.eyes_closed_indicator is False
    assert snap.mouth is not None and snap.mouth.mouth_open_indicator is False
    assert "_neutral" not in snap.selected_blendshapes
    assert "unlistedCustomScore" not in snap.selected_blendshapes
    assert snap.selected_blendshapes["eyeBlinkLeft"] == 0.12
    assert snap.quality.landmark_count == 478
    assert snap.quality.has_iris_landmarks is True
    assert snap.quality.quality_score == pytest.approx(1.0, abs=0.01)

    # No-face output
    no_face_output = FaceLandmarkerOutput(
        frame_sequence=43,
        captured_at=now,
        monotonic_ts=12.6,
        processed_at=now,
        inference_time_ms=4.1,
        face_present=False,
        face_count=0,
        landmark_count=0,
    )
    empty_snap = extractor.extract(no_face_output)
    assert empty_snap.face_present is False
    assert empty_snap.head_pose is None
    assert empty_snap.eyes is None
    assert empty_snap.mouth is None
    assert empty_snap.selected_blendshapes == {}
    assert empty_snap.quality.quality_score == 0.0

    # select_blendshapes filters deterministically
    assert select_blendshapes({"_neutral": 0.5, "browInnerUp": 0.33339}) == {"browInnerUp": 0.3334}
