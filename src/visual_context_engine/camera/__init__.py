"""Camera capture and frame sampling layer (M2)."""

from visual_context_engine.camera.capture import (
    CameraBackend,
    CameraCapture,
    CameraConfig,
    CameraError,
    CameraOpenError,
    CameraPermissionError,
    CameraState,
    CameraStatus,
    CapturedFrame,
    LatestFrameBuffer,
    OpenCVV4L2Backend,
    VideoCaptureHandle,
)
from visual_context_engine.camera.frame_sampler import FrameSampler, SamplerStats

__all__ = [
    "CameraBackend",
    "CameraCapture",
    "CameraConfig",
    "CameraError",
    "CameraOpenError",
    "CameraPermissionError",
    "CameraState",
    "CameraStatus",
    "CapturedFrame",
    "FrameSampler",
    "LatestFrameBuffer",
    "OpenCVV4L2Backend",
    "SamplerStats",
    "VideoCaptureHandle",
]
