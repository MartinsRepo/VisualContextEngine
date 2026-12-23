"""Feature extraction layer package (M4: head pose, eye, mouth, gaze, and blendshape features)."""

from visual_context_engine.features.eye_features import (
    EyeFeatures,
    GazeDirectionEstimate,
    extract_eye_features,
)
from visual_context_engine.features.face_features import (
    FEATURE_SCHEMA_VERSION,
    SELECTED_BLENDSHAPE_KEYS,
    FaceFeatureExtractor,
    FaceFeatureQuality,
    FaceFeatureSnapshot,
    select_blendshapes,
)
from visual_context_engine.features.head_pose import (
    HeadPoseFeatures,
    extract_head_pose,
    extract_head_pose_from_landmarks,
    extract_head_pose_from_matrix,
)
from visual_context_engine.features.mouth_features import (
    MouthFeatures,
    extract_mouth_features,
)

__all__ = [
    "FEATURE_SCHEMA_VERSION",
    "SELECTED_BLENDSHAPE_KEYS",
    "EyeFeatures",
    "FaceFeatureExtractor",
    "FaceFeatureQuality",
    "FaceFeatureSnapshot",
    "GazeDirectionEstimate",
    "HeadPoseFeatures",
    "MouthFeatures",
    "extract_eye_features",
    "extract_head_pose",
    "extract_head_pose_from_landmarks",
    "extract_head_pose_from_matrix",
    "extract_mouth_features",
    "select_blendshapes",
]
