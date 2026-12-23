"""Mouth aperture and geometric lip-movement feature extraction (M4).

All outputs are strictly geometric measurements or raw MediaPipe model scores
and must not be interpreted as emotions or psychological states.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from visual_context_engine.vision.face_landmarker import NormalizedLandmarkPoint

# Verified MediaPipe FACE_LANDMARKS_LIPS indices
MOUTH_CORNER_RIGHT = 61  # subject's right / image left
MOUTH_CORNER_LEFT = 291  # subject's left / image right
MOUTH_INNER_VERTICAL_PAIRS: tuple[tuple[int, int], ...] = (
    (13, 14),  # center inner upper/lower lip
    (82, 87),  # right-of-center inner lip
    (312, 317),  # left-of-center inner lip
)

# Reference outer eye corners for scale-invariant mouth width ratio
RIGHT_EYE_OUTER = 33
LEFT_EYE_OUTER = 263

# Calibration range for normalizing Mouth Aspect Ratio (MAR) to [0.0, 1.0]
MAR_MIN_CLOSED = 0.02
MAR_MAX_OPEN = 0.65

MOUTH_OPEN_MAR_THRESHOLD = 0.15
MOUTH_OPEN_JAW_THRESHOLD = 0.25


@dataclass(frozen=True, slots=True)
class MouthFeatures:
    """Geometric mouth-opening indicators and lip-movement blendshape scores."""

    mar: float | None
    mouth_aperture: float | None
    mouth_width_ratio: float | None
    jaw_open_score: float | None
    lip_corner_pull_score: float | None
    lip_pucker_score: float | None
    mouth_open_indicator: bool


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _dist_2d(a: NormalizedLandmarkPoint, b: NormalizedLandmarkPoint) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def extract_mouth_features(
    *,
    landmarks: Sequence[NormalizedLandmarkPoint],
    blendshapes: Mapping[str, float] | None = None,
) -> MouthFeatures:
    """Extract Mouth Aspect Ratio (MAR), normalized aperture, and lip-movement scores."""
    bs = blendshapes or {}

    max_lip_idx = max(
        [
            MOUTH_CORNER_RIGHT,
            MOUTH_CORNER_LEFT,
            *(idx for pair in MOUTH_INNER_VERTICAL_PAIRS for idx in pair),
        ]
    )
    mar: float | None = None
    mouth_aperture: float | None = None
    mouth_width_ratio: float | None = None

    if len(landmarks) > max_lip_idx:
        mouth_width = _dist_2d(landmarks[MOUTH_CORNER_RIGHT], landmarks[MOUTH_CORNER_LEFT])
        if mouth_width > 1e-6:
            vert_mean = sum(
                _dist_2d(landmarks[u], landmarks[v]) for u, v in MOUTH_INNER_VERTICAL_PAIRS
            ) / len(MOUTH_INNER_VERTICAL_PAIRS)
            mar = round(vert_mean / mouth_width, 4)
            norm = (mar - MAR_MIN_CLOSED) / (MAR_MAX_OPEN - MAR_MIN_CLOSED)
            mouth_aperture = round(_clamp(norm, 0.0, 1.0), 4)

            if len(landmarks) > max(RIGHT_EYE_OUTER, LEFT_EYE_OUTER):
                inter_ocular = _dist_2d(landmarks[RIGHT_EYE_OUTER], landmarks[LEFT_EYE_OUTER])
                if inter_ocular > 1e-6:
                    mouth_width_ratio = round(mouth_width / inter_ocular, 4)

    jaw_open = round(float(bs["jawOpen"]), 4) if "jawOpen" in bs else None

    smile_scores = [
        float(bs[k]) for k in ("mouthSmileLeft", "mouthSmileRight") if k in bs
    ]
    lip_corner_pull = (
        round(sum(smile_scores) / len(smile_scores), 4) if smile_scores else None
    )

    lip_pucker = round(float(bs["mouthPucker"]), 4) if "mouthPucker" in bs else None

    mouth_open_indicator = (mar is not None and mar >= MOUTH_OPEN_MAR_THRESHOLD) or (
        jaw_open is not None and jaw_open >= MOUTH_OPEN_JAW_THRESHOLD
    )

    return MouthFeatures(
        mar=mar,
        mouth_aperture=mouth_aperture,
        mouth_width_ratio=mouth_width_ratio,
        jaw_open_score=jaw_open,
        lip_corner_pull_score=lip_corner_pull,
        lip_pucker_score=lip_pucker,
        mouth_open_indicator=mouth_open_indicator,
    )
