"""Unified normalized face feature extraction from MediaPipe Face Landmarker outputs (M4).

Produces compact, documented numerical measurements and selected MediaPipe model
scores rather than forwarding raw landmarks or video frames. Outputs describe
approximate geometric signals only — never emotions, intentions, attention, or
identity.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from visual_context_engine.features.eye_features import EyeFeatures, extract_eye_features
from visual_context_engine.features.head_pose import (
    LEFT_EYE_OUTER_IDX,
    RIGHT_EYE_OUTER_IDX,
    HeadPoseFeatures,
    extract_head_pose,
)
from visual_context_engine.features.mouth_features import MouthFeatures, extract_mouth_features
from visual_context_engine.vision.face_landmarker import (
    FaceLandmarkerOutput,
    NormalizedLandmarkPoint,
)

FEATURE_SCHEMA_VERSION = "1.0"

# Curated subset of MediaPipe Face Landmarker blendshape scores (0.0..1.0).
# These are raw model scores describing facial muscle/geometry movement, NOT emotion probabilities.
SELECTED_BLENDSHAPE_KEYS: tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "jawOpen",
    "mouthClose",
    "mouthPucker",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthPressLeft",
    "mouthPressRight",
)


@dataclass(frozen=True, slots=True)
class FaceFeatureQuality:
    """Signal-quality metadata for the extracted feature snapshot."""

    landmark_count: int
    has_iris_landmarks: bool
    has_transformation_matrix: bool
    has_blendshapes: bool
    face_scale: float | None
    quality_score: float


@dataclass(frozen=True, slots=True)
class FaceFeatureSnapshot:
    """Normalized, versioned feature snapshot for a single processed frame."""

    schema_version: str
    frame_sequence: int
    captured_at: datetime
    monotonic_ts: float
    face_present: bool
    face_count: int
    head_pose: HeadPoseFeatures | None
    eyes: EyeFeatures | None
    mouth: MouthFeatures | None
    selected_blendshapes: dict[str, float] = field(default_factory=dict)
    quality: FaceFeatureQuality = field(
        default_factory=lambda: FaceFeatureQuality(
            landmark_count=0,
            has_iris_landmarks=False,
            has_transformation_matrix=False,
            has_blendshapes=False,
            face_scale=None,
            quality_score=0.0,
        )
    )


def select_blendshapes(blendshapes: Mapping[str, float]) -> dict[str, float]:
    """Filter MediaPipe blendshapes to the documented subset of useful movement scores."""
    return {
        key: round(float(blendshapes[key]), 4)
        for key in SELECTED_BLENDSHAPE_KEYS
        if key in blendshapes
    }


def _compute_face_scale(landmarks: Sequence[NormalizedLandmarkPoint]) -> float | None:
    """Return inter-ocular distance in normalized image coordinates (0.0..~1.0)."""
    if len(landmarks) <= max(RIGHT_EYE_OUTER_IDX, LEFT_EYE_OUTER_IDX):
        return None
    right_eye = landmarks[RIGHT_EYE_OUTER_IDX]
    left_eye = landmarks[LEFT_EYE_OUTER_IDX]
    return round(math.hypot(left_eye.x - right_eye.x, left_eye.y - right_eye.y), 4)


def _compute_quality(
    *,
    face_present: bool,
    landmark_count: int,
    has_matrix: bool,
    has_blendshapes: bool,
    face_scale: float | None,
) -> FaceFeatureQuality:
    has_iris = landmark_count >= 478
    if not face_present:
        return FaceFeatureQuality(
            landmark_count=0,
            has_iris_landmarks=False,
            has_transformation_matrix=False,
            has_blendshapes=False,
            face_scale=None,
            quality_score=0.0,
        )

    score = 0.0
    if landmark_count >= 468:
        score += 0.35
    elif landmark_count > 0:
        score += 0.15
    if has_iris:
        score += 0.15
    if has_matrix:
        score += 0.20
    if has_blendshapes:
        score += 0.15
    if face_scale is not None:
        # Full scale contribution once inter-ocular distance >= 0.15 of frame width
        score += 0.15 * min(1.0, face_scale / 0.15)

    return FaceFeatureQuality(
        landmark_count=landmark_count,
        has_iris_landmarks=has_iris,
        has_transformation_matrix=has_matrix,
        has_blendshapes=has_blendshapes,
        face_scale=face_scale,
        quality_score=round(min(1.0, score), 4),
    )


class FaceFeatureExtractor:
    """Stateless extractor turning FaceLandmarkerOutput into FaceFeatureSnapshot."""

    def extract(self, output: FaceLandmarkerOutput) -> FaceFeatureSnapshot:
        """Compute normalized head, eye, mouth, gaze, blendshape, and quality features."""
        if not output.face_present:
            return FaceFeatureSnapshot(
                schema_version=FEATURE_SCHEMA_VERSION,
                frame_sequence=output.frame_sequence,
                captured_at=output.captured_at,
                monotonic_ts=output.monotonic_ts,
                face_present=False,
                face_count=0,
                head_pose=None,
                eyes=None,
                mouth=None,
                selected_blendshapes={},
                quality=_compute_quality(
                    face_present=False,
                    landmark_count=0,
                    has_matrix=False,
                    has_blendshapes=False,
                    face_scale=None,
                ),
            )

        head_pose = extract_head_pose(
            landmarks=output.landmarks,
            transformation_matrix=output.transformation_matrix,
        )
        eyes = extract_eye_features(
            landmarks=output.landmarks,
            blendshapes=output.blendshapes,
        )
        mouth = extract_mouth_features(
            landmarks=output.landmarks,
            blendshapes=output.blendshapes,
        )
        selected_bs = select_blendshapes(output.blendshapes)
        face_scale = _compute_face_scale(output.landmarks)
        quality = _compute_quality(
            face_present=True,
            landmark_count=output.landmark_count,
            has_matrix=output.transformation_matrix is not None,
            has_blendshapes=bool(output.blendshapes),
            face_scale=face_scale,
        )

        return FaceFeatureSnapshot(
            schema_version=FEATURE_SCHEMA_VERSION,
            frame_sequence=output.frame_sequence,
            captured_at=output.captured_at,
            monotonic_ts=output.monotonic_ts,
            face_present=True,
            face_count=output.face_count,
            head_pose=head_pose,
            eyes=eyes,
            mouth=mouth,
            selected_blendshapes=selected_bs,
            quality=quality,
        )
