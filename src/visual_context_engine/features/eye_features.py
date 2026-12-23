"""Eye aperture and approximate gaze-direction feature extraction (M4).

Anatomical convention (consistent with MediaPipe FaceLandmarksConnections & blendshapes):
- Left eye  = subject's anatomical left eye (image right in unmirrored camera frame).
- Right eye = subject's anatomical right eye (image left in unmirrored camera frame).

Gaze direction convention (approximate estimate only — NOT a calibrated eye tracker):
- horizontal in [-1.0, +1.0]: negative = looking toward subject's right (image left),
                              positive = looking toward subject's left (image right).
- vertical   in [-1.0, +1.0]: negative = looking downward,
                              positive = looking upward.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from visual_context_engine.vision.face_landmarker import NormalizedLandmarkPoint

# Subject's anatomical RIGHT eye (MediaPipe FACE_LANDMARKS_RIGHT_EYE)
RIGHT_EYE_OUTER = 33
RIGHT_EYE_INNER = 133
RIGHT_EYE_VERTICAL_PAIRS: tuple[tuple[int, int], ...] = (
    (159, 145),
    (158, 153),
    (160, 144),
)
RIGHT_IRIS_CENTER = 468

# Subject's anatomical LEFT eye (MediaPipe FACE_LANDMARKS_LEFT_EYE)
LEFT_EYE_INNER = 362
LEFT_EYE_OUTER = 263
LEFT_EYE_VERTICAL_PAIRS: tuple[tuple[int, int], ...] = (
    (386, 374),
    (385, 380),
    (387, 373),
)
LEFT_IRIS_CENTER = 473

# Calibration range for normalizing dimensionless Eye Aspect Ratio (EAR) to [0.0, 1.0]
EAR_MIN_CLOSED = 0.05
EAR_MAX_OPEN = 0.35

EYES_CLOSED_EAR_THRESHOLD = 0.16
EYES_CLOSED_BLINK_THRESHOLD = 0.55
GAZE_CENTER_DEADZONE = 0.22


@dataclass(frozen=True, slots=True)
class GazeDirectionEstimate:
    """Approximate gaze-direction indicator (not a calibrated eye tracker)."""

    horizontal: float
    vertical: float
    direction_label: Literal["center", "left", "right", "up", "down", "unavailable"]
    method: Literal["iris_and_blendshapes", "iris_only", "blendshapes_only", "unavailable"]
    is_approximate: bool = True


@dataclass(frozen=True, slots=True)
class EyeFeatures:
    """Geometric eye-opening indicators, blink scores, and approximate gaze."""

    left_ear: float | None
    right_ear: float | None
    mean_ear: float | None
    left_aperture: float | None
    right_aperture: float | None
    mean_aperture: float | None
    left_blink_score: float | None
    right_blink_score: float | None
    eyes_closed_indicator: bool
    gaze_estimate: GazeDirectionEstimate


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _dist_2d(a: NormalizedLandmarkPoint, b: NormalizedLandmarkPoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _compute_eye_ear(
    landmarks: Sequence[NormalizedLandmarkPoint],
    corner_a: int,
    corner_b: int,
    vertical_pairs: Sequence[tuple[int, int]],
) -> float | None:
    max_idx = max([corner_a, corner_b, *(idx for pair in vertical_pairs for idx in pair)])
    if len(landmarks) <= max_idx:
        return None
    horiz = _dist_2d(landmarks[corner_a], landmarks[corner_b])
    if horiz < 1e-6:
        return None
    vert_mean = sum(_dist_2d(landmarks[u], landmarks[v]) for u, v in vertical_pairs) / len(
        vertical_pairs
    )
    return round(vert_mean / horiz, 4)


def _normalize_ear(ear: float | None) -> float | None:
    if ear is None:
        return None
    norm = (ear - EAR_MIN_CLOSED) / (EAR_MAX_OPEN - EAR_MIN_CLOSED)
    return round(_clamp(norm, 0.0, 1.0), 4)


def _iris_gaze_offset(
    landmarks: Sequence[NormalizedLandmarkPoint],
) -> tuple[float, float] | None:
    """Estimate normalized (horizontal, vertical) gaze offset in [-1, 1] from iris landmarks."""
    required = max(
        RIGHT_IRIS_CENTER,
        LEFT_IRIS_CENTER,
        RIGHT_EYE_OUTER,
        RIGHT_EYE_INNER,
        LEFT_EYE_INNER,
        LEFT_EYE_OUTER,
        159,
        145,
        386,
        374,
    )
    if len(landmarks) <= required:
        return None

    horiz_samples: list[float] = []
    vert_samples: list[float] = []

    eye_specs = (
        # (leftmost_image_corner, rightmost_image_corner, upper_lid, lower_lid, iris_center)
        (RIGHT_EYE_OUTER, RIGHT_EYE_INNER, 159, 145, RIGHT_IRIS_CENTER),
        (LEFT_EYE_INNER, LEFT_EYE_OUTER, 386, 374, LEFT_IRIS_CENTER),
    )

    for c_left, c_right, lid_top, lid_bottom, iris_idx in eye_specs:
        p_left = landmarks[c_left]
        p_right = landmarks[c_right]
        p_top = landmarks[lid_top]
        p_bottom = landmarks[lid_bottom]
        p_iris = landmarks[iris_idx]

        eye_w = p_right.x - p_left.x
        eye_h = p_bottom.y - p_top.y
        if abs(eye_w) > 1e-5:
            h_ratio = (p_iris.x - p_left.x) / eye_w
            horiz_samples.append(_clamp((h_ratio - 0.5) * 2.0, -1.0, 1.0))
        if abs(eye_h) > 1e-5:
            v_mid = 0.5 * (p_top.y + p_bottom.y)
            # Positive vertical = looking up (smaller y in image coordinates)
            vert_samples.append(_clamp((v_mid - p_iris.y) / (0.5 * abs(eye_h)), -1.0, 1.0))

    if not horiz_samples or not vert_samples:
        return None
    return (
        sum(horiz_samples) / len(horiz_samples),
        sum(vert_samples) / len(vert_samples),
    )


def _blendshape_gaze_offset(blendshapes: Mapping[str, float]) -> tuple[float, float] | None:
    """Estimate normalized (horizontal, vertical) gaze offset from MediaPipe eyeLook scores."""
    needed = (
        "eyeLookOutLeft",
        "eyeLookInLeft",
        "eyeLookOutRight",
        "eyeLookInRight",
        "eyeLookUpLeft",
        "eyeLookDownLeft",
        "eyeLookUpRight",
        "eyeLookDownRight",
    )
    if not any(k in blendshapes for k in needed):
        return None

    look_subj_left = 0.5 * (
        blendshapes.get("eyeLookOutLeft", 0.0) + blendshapes.get("eyeLookInRight", 0.0)
    )
    look_subj_right = 0.5 * (
        blendshapes.get("eyeLookOutRight", 0.0) + blendshapes.get("eyeLookInLeft", 0.0)
    )
    look_up = 0.5 * (
        blendshapes.get("eyeLookUpLeft", 0.0) + blendshapes.get("eyeLookUpRight", 0.0)
    )
    look_down = 0.5 * (
        blendshapes.get("eyeLookDownLeft", 0.0) + blendshapes.get("eyeLookDownRight", 0.0)
    )

    return (
        _clamp(look_subj_left - look_subj_right, -1.0, 1.0),
        _clamp(look_up - look_down, -1.0, 1.0),
    )


def _classify_gaze(
    horizontal: float,
    vertical: float,
) -> Literal["center", "left", "right", "up", "down"]:
    if abs(horizontal) < GAZE_CENTER_DEADZONE and abs(vertical) < GAZE_CENTER_DEADZONE:
        return "center"
    if abs(horizontal) >= abs(vertical):
        return "left" if horizontal > 0 else "right"
    return "up" if vertical > 0 else "down"


def extract_eye_features(
    *,
    landmarks: Sequence[NormalizedLandmarkPoint],
    blendshapes: Mapping[str, float] | None = None,
) -> EyeFeatures:
    """Extract left/right eye aperture, blink scores, and approximate gaze estimate."""
    bs = blendshapes or {}

    left_ear = _compute_eye_ear(
        landmarks, LEFT_EYE_INNER, LEFT_EYE_OUTER, LEFT_EYE_VERTICAL_PAIRS
    )
    right_ear = _compute_eye_ear(
        landmarks, RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_EYE_VERTICAL_PAIRS
    )
    ears = [val for val in (left_ear, right_ear) if val is not None]
    mean_ear = round(sum(ears) / len(ears), 4) if ears else None

    left_aperture = _normalize_ear(left_ear)
    right_aperture = _normalize_ear(right_ear)
    apertures = [val for val in (left_aperture, right_aperture) if val is not None]
    mean_aperture = round(sum(apertures) / len(apertures), 4) if apertures else None

    left_blink = round(float(bs["eyeBlinkLeft"]), 4) if "eyeBlinkLeft" in bs else None
    right_blink = round(float(bs["eyeBlinkRight"]), 4) if "eyeBlinkRight" in bs else None

    blink_closed = (
        left_blink is not None
        and right_blink is not None
        and min(left_blink, right_blink) >= EYES_CLOSED_BLINK_THRESHOLD
    )
    ear_closed = mean_ear is not None and mean_ear <= EYES_CLOSED_EAR_THRESHOLD
    eyes_closed_indicator = blink_closed or ear_closed

    iris_xy = _iris_gaze_offset(landmarks)
    bs_xy = _blendshape_gaze_offset(bs)

    if iris_xy is not None and bs_xy is not None:
        horiz = round(_clamp(0.5 * iris_xy[0] + 0.5 * bs_xy[0], -1.0, 1.0), 4)
        vert = round(_clamp(0.5 * iris_xy[1] + 0.5 * bs_xy[1], -1.0, 1.0), 4)
        gaze = GazeDirectionEstimate(
            horizontal=horiz,
            vertical=vert,
            direction_label=_classify_gaze(horiz, vert),
            method="iris_and_blendshapes",
            is_approximate=True,
        )
    elif iris_xy is not None:
        horiz = round(iris_xy[0], 4)
        vert = round(iris_xy[1], 4)
        gaze = GazeDirectionEstimate(
            horizontal=horiz,
            vertical=vert,
            direction_label=_classify_gaze(horiz, vert),
            method="iris_only",
            is_approximate=True,
        )
    elif bs_xy is not None:
        horiz = round(bs_xy[0], 4)
        vert = round(bs_xy[1], 4)
        gaze = GazeDirectionEstimate(
            horizontal=horiz,
            vertical=vert,
            direction_label=_classify_gaze(horiz, vert),
            method="blendshapes_only",
            is_approximate=True,
        )
    else:
        gaze = GazeDirectionEstimate(
            horizontal=0.0,
            vertical=0.0,
            direction_label="unavailable",
            method="unavailable",
            is_approximate=True,
        )

    return EyeFeatures(
        left_ear=left_ear,
        right_ear=right_ear,
        mean_ear=mean_ear,
        left_aperture=left_aperture,
        right_aperture=right_aperture,
        mean_aperture=mean_aperture,
        left_blink_score=left_blink,
        right_blink_score=right_blink,
        eyes_closed_indicator=eyes_closed_indicator,
        gaze_estimate=gaze,
    )
