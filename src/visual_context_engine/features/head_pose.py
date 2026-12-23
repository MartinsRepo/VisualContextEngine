"""Approximate head orientation extraction from MediaPipe outputs (M4).

Coordinate & sign conventions (canonical MediaPipe camera-facing frame):
- yaw_deg   : Rotation around vertical (+Y) axis in degrees.
              Positive = head turned toward subject's left (image right);
              Negative = head turned toward subject's right (image left).
- pitch_deg : Rotation around horizontal (+X) axis in degrees.
              Positive = head pitched upward (looking up);
              Negative = head pitched downward (looking down).
- roll_deg  : Rotation around depth (+Z) axis in degrees.
              Positive = counter-clockwise tilt in camera view
              (subject's right ear lower than left ear);
              Negative = clockwise tilt.

These values are approximate geometric measurements, not clinical or calibrated
pose ground truth.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from visual_context_engine.vision.face_landmarker import NormalizedLandmarkPoint

# Reference MediaPipe Face Mesh indices for landmark-only fallback
NOSE_TIP_IDX = 1
FOREHEAD_IDX = 10
CHIN_IDX = 152
RIGHT_EYE_OUTER_IDX = 33
LEFT_EYE_OUTER_IDX = 263

FRONTAL_YAW_THRESHOLD_DEG = 15.0
FRONTAL_PITCH_THRESHOLD_DEG = 15.0


@dataclass(frozen=True, slots=True)
class HeadPoseFeatures:
    """Approximate head orientation angles in degrees."""

    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    source: Literal["transformation_matrix", "landmarks_fallback"]
    orientation_label: str
    is_frontal: bool


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _classify_orientation(yaw_deg: float, pitch_deg: float) -> tuple[str, bool]:
    """Return a strictly geometric orientation label and frontal boolean."""
    abs_yaw = abs(yaw_deg)
    abs_pitch = abs(pitch_deg)
    if abs_yaw < FRONTAL_YAW_THRESHOLD_DEG and abs_pitch < FRONTAL_PITCH_THRESHOLD_DEG:
        return "center", True
    if abs_yaw >= abs_pitch:
        return ("turned_left" if yaw_deg > 0 else "turned_right"), False
    return ("tilted_up" if pitch_deg > 0 else "tilted_down"), False


def extract_head_pose_from_matrix(
    transformation_matrix: Sequence[Sequence[float]],
) -> HeadPoseFeatures | None:
    """Extract approximate yaw, pitch, and roll (degrees) from a 4x4 transformation matrix.

    Decomposes the normalized upper-left 3x3 rotation matrix using intrinsic
    Z (roll) - Y (yaw) - X (pitch) Tait-Bryan angles, negating pitch so positive
    pitch corresponds to tilting upward.
    """
    mat = np.asarray(transformation_matrix, dtype=np.float64)
    if mat.shape[0] < 3 or mat.shape[1] < 3:
        return None

    rot = mat[:3, :3].copy()
    col_norms = np.linalg.norm(rot, axis=0)
    if np.any(col_norms < 1e-6):
        return None
    rot /= col_norms

    sin_yaw = _clamp(-float(rot[2, 0]), -1.0, 1.0)
    yaw_rad = math.asin(sin_yaw)

    if abs(sin_yaw) >= 0.99999:
        # Gimbal lock near +/-90 deg yaw
        pitch_rad = -math.atan2(-float(rot[1, 2]), float(rot[1, 1]))
        roll_rad = 0.0
    else:
        pitch_rad = -math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        roll_rad = math.atan2(float(rot[1, 0]), float(rot[0, 0]))

    yaw_deg = round(math.degrees(yaw_rad), 2)
    pitch_deg = round(math.degrees(pitch_rad), 2)
    roll_deg = round(math.degrees(roll_rad), 2)
    label, is_frontal = _classify_orientation(yaw_deg, pitch_deg)

    return HeadPoseFeatures(
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        source="transformation_matrix",
        orientation_label=label,
        is_frontal=is_frontal,
    )


def extract_head_pose_from_landmarks(
    landmarks: Sequence[NormalizedLandmarkPoint],
) -> HeadPoseFeatures | None:
    """Fallback geometric head-orientation estimate when no 4x4 matrix is present."""
    required_max = max(
        NOSE_TIP_IDX,
        FOREHEAD_IDX,
        CHIN_IDX,
        RIGHT_EYE_OUTER_IDX,
        LEFT_EYE_OUTER_IDX,
    )
    if len(landmarks) <= required_max:
        return None

    nose = landmarks[NOSE_TIP_IDX]
    forehead = landmarks[FOREHEAD_IDX]
    chin = landmarks[CHIN_IDX]
    right_eye = landmarks[RIGHT_EYE_OUTER_IDX]
    left_eye = landmarks[LEFT_EYE_OUTER_IDX]

    dx_eyes = left_eye.x - right_eye.x
    dy_eyes = left_eye.y - right_eye.y
    eye_dist = math.hypot(dx_eyes, dy_eyes)
    face_height = abs(chin.y - forehead.y)
    if eye_dist < 1e-6 or face_height < 1e-6:
        return None

    # Roll from eye-line angle (negated because image +Y points downward)
    roll_deg = round(math.degrees(math.atan2(-dy_eyes, dx_eyes)), 2)

    # Approximate yaw from horizontal nose offset relative to eye midpoint
    eye_mid_x = 0.5 * (left_eye.x + right_eye.x)
    yaw_ratio = _clamp((nose.x - eye_mid_x) / (0.5 * eye_dist), -1.0, 1.0)
    yaw_deg = round(math.degrees(math.asin(yaw_ratio)) * 0.85, 2)

    # Approximate pitch from vertical nose position relative to forehead-chin midpoint
    vertical_mid_y = 0.5 * (forehead.y + chin.y)
    pitch_ratio = _clamp((vertical_mid_y - nose.y) / (0.5 * face_height), -1.0, 1.0)
    pitch_deg = round(math.degrees(math.asin(pitch_ratio)) * 0.85, 2)

    label, is_frontal = _classify_orientation(yaw_deg, pitch_deg)
    return HeadPoseFeatures(
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        source="landmarks_fallback",
        orientation_label=label,
        is_frontal=is_frontal,
    )


def extract_head_pose(
    *,
    landmarks: Sequence[NormalizedLandmarkPoint],
    transformation_matrix: Sequence[Sequence[float]] | None = None,
) -> HeadPoseFeatures | None:
    """Extract head orientation, preferring MediaPipe's 4x4 transformation matrix."""
    if transformation_matrix is not None:
        from_matrix = extract_head_pose_from_matrix(transformation_matrix)
        if from_matrix is not None:
            return from_matrix
    return extract_head_pose_from_landmarks(landmarks)
