#!/usr/bin/env python3
"""Local-only webcam preview window with MediaPipe Face Landmarker overlay (M3 visual check).

Uses the actual M2/M3 pipeline (CameraCapture -> FrameSampler -> FaceLandmarkerWorker)
and renders landmarks, facial contours, and blendshape telemetry locally via OpenCV.
Raw video frames remain strictly local and are never sent over the API.

Keyboard shortcuts:
  q / Esc : Quit and release camera
  m       : Toggle horizontal mirror view
  t       : Toggle full face mesh tessellation
  p       : Toggle individual landmark points
  b       : Toggle top blendshape bar overlay
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from mediapipe.tasks.python.vision import FaceLandmarksConnections

from visual_context_engine.camera import (
    CameraCapture,
    CameraConfig,
    CameraOpenError,
    CameraStatus,
    FrameSampler,
)
from visual_context_engine.features import FaceFeatureExtractor, FaceFeatureSnapshot
from visual_context_engine.vision import (
    FaceLandmarkerConfig,
    FaceLandmarkerOutput,
    FaceLandmarkerWorker,
    ModelInitializationError,
    NormalizedLandmarkPoint,
    VisionStatus,
)

WINDOW_TITLE = "VisualContextEngine — Face Landmarks Visual Control"

# BGR color palette for clean visual inspection
COLOR_TESSELATION = (90, 90, 90)
COLOR_OVAL = (220, 200, 80)
COLOR_EYEBROW = (255, 190, 90)
COLOR_EYE = (80, 230, 120)
COLOR_IRIS = (0, 240, 255)
COLOR_LIPS = (90, 140, 255)
COLOR_NOSE = (220, 220, 220)
COLOR_POINT = (0, 255, 180)
COLOR_HUD_BG = (20, 20, 24)
COLOR_TEXT = (240, 240, 240)
COLOR_TEXT_DIM = (175, 180, 190)
COLOR_OK = (80, 230, 120)
COLOR_WARN = (60, 180, 255)


@dataclass(slots=True)
class OverlayOptions:
    """Interactive visual overlay toggles."""

    mirror: bool = True
    show_tesselation: bool = True
    show_points: bool = False
    show_blendshapes: bool = True


def parse_device(value: str) -> int | str:
    stripped = value.strip()
    return int(stripped) if stripped.isdigit() else stripped


def _landmark_pixel(
    point: NormalizedLandmarkPoint,
    width: int,
    height: int,
    *,
    mirror: bool,
) -> tuple[int, int]:
    x_norm = (1.0 - point.x) if mirror else point.x
    px = int(round(x_norm * (width - 1)))
    py = int(round(point.y * (height - 1)))
    return max(0, min(width - 1, px)), max(0, min(height - 1, py))


def _draw_connections(
    canvas: np.ndarray,
    pixels: list[tuple[int, int]],
    connections: Iterable[Any],
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    count = len(pixels)
    for conn in connections:
        start_idx = conn.start
        end_idx = conn.end
        if 0 <= start_idx < count and 0 <= end_idx < count:
            cv2.line(canvas, pixels[start_idx], pixels[end_idx], color, thickness, cv2.LINE_AA)


def _draw_hud(
    canvas: np.ndarray,
    cam_status: CameraStatus,
    vis_status: VisionStatus,
    result: FaceLandmarkerOutput | None,
    features: FaceFeatureSnapshot | None,
    options: OverlayOptions,
) -> None:
    height, width = canvas.shape[:2]

    # Top-left status bar
    panel_w = min(370, width - 16)
    top_blendshapes: list[tuple[str, float]] = []
    if options.show_blendshapes and result is not None and result.blendshapes:
        top_blendshapes = sorted(
            ((k, v) for k, v in result.blendshapes.items() if not k.startswith("_")),
            key=lambda kv: kv[1],
            reverse=True,
        )[:5]

    has_feature_lines = bool(features is not None and features.face_present)
    base_h = 152 if has_feature_lines else 92
    panel_h = base_h + (14 + len(top_blendshapes) * 18 if top_blendshapes else 0)
    panel_h = min(panel_h, height - 40)

    overlay = canvas.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), COLOR_HUD_BG, -1)
    cv2.addWeighted(overlay, 0.70, canvas, 0.30, 0.0, canvas)

    face_detected = bool(result is not None and result.face_present)
    badge_text = "FACE DETECTED" if face_detected else "NO FACE"
    badge_color = COLOR_OK if face_detected else COLOR_WARN
    cv2.putText(
        canvas,
        badge_text,
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        badge_color,
        2,
        cv2.LINE_AA,
    )

    lm_count = result.landmark_count if result is not None else 0
    infer_ms = vis_status.last_inference_ms or 0.0
    cv2.putText(
        canvas,
        f"Cam: {cam_status.actual_fps:4.1f} fps | Vision: {vis_status.inference_fps:4.1f} fps",
        (18, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Landmarks: {lm_count} | Infer: {infer_ms:4.1f} ms",
        (18, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        COLOR_TEXT_DIM,
        1,
        cv2.LINE_AA,
    )

    next_y = 102
    if has_feature_lines and features is not None:
        if features.head_pose is not None:
            hp = features.head_pose
            pose_text = (
                f"Pose Y:{hp.yaw_deg:+5.1f} P:{hp.pitch_deg:+5.1f} "
                f"R:{hp.roll_deg:+5.1f} ({hp.orientation_label})"
            )
            cv2.putText(
                canvas,
                pose_text,
                (18, next_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                COLOR_OVAL,
                1,
                cv2.LINE_AA,
            )
            next_y += 20
        if features.eyes is not None:
            gaze = features.eyes.gaze_estimate
            ear_txt = f"{features.eyes.mean_ear:.2f}" if features.eyes.mean_ear is not None else "-"
            eye_text = (
                f"Eyes EAR:{ear_txt} closed:{features.eyes.eyes_closed_indicator} "
                f"| Gaze:{gaze.direction_label}"
            )
            cv2.putText(
                canvas,
                eye_text,
                (18, next_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                COLOR_EYE,
                1,
                cv2.LINE_AA,
            )
            next_y += 20
        if features.mouth is not None:
            mar_txt = f"{features.mouth.mar:.2f}" if features.mouth.mar is not None else "-"
            cv2.putText(
                canvas,
                f"Mouth MAR:{mar_txt} open:{features.mouth.mouth_open_indicator}",
                (18, next_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                COLOR_LIPS,
                1,
                cv2.LINE_AA,
            )
            next_y += 20

    if top_blendshapes:
        y = next_y + 4
        bar_x = 185
        bar_max_w = max(40, panel_w - bar_x - 16)
        for name, score in top_blendshapes:
            if y + 10 > 8 + panel_h:
                break
            short_name = name if len(name) <= 20 else name[:19] + "."
            cv2.putText(
                canvas,
                f"{short_name:<20}",
                (18, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                COLOR_TEXT,
                1,
                cv2.LINE_AA,
            )
            clamped = max(0.0, min(1.0, score))
            cv2.rectangle(canvas, (bar_x, y - 9), (bar_x + bar_max_w, y), (55, 55, 65), -1)
            fill_w = int(round(bar_max_w * clamped))
            if fill_w > 0:
                cv2.rectangle(canvas, (bar_x, y - 9), (bar_x + fill_w, y), COLOR_EYE, -1)
            y += 18

    # Bottom shortcut bar
    footer = "[q/Esc] Quit  [m] Mirror  [t] Mesh  [p] Points  [b] Blendshapes"
    footer_y = height - 10
    cv2.rectangle(canvas, (0, height - 28), (width, height), COLOR_HUD_BG, -1)
    cv2.putText(
        canvas,
        footer,
        (10, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        COLOR_TEXT_DIM,
        1,
        cv2.LINE_AA,
    )


def draw_landmarks_overlay(
    frame_bgr: np.ndarray,
    result: FaceLandmarkerOutput | None,
    cam_status: CameraStatus,
    vis_status: VisionStatus,
    options: OverlayOptions,
    features: FaceFeatureSnapshot | None = None,
) -> np.ndarray:
    """Render facial landmark contours, points, and HUD onto a copy of frame_bgr."""
    canvas = cv2.flip(frame_bgr, 1) if options.mirror else frame_bgr.copy()
    height, width = canvas.shape[:2]

    if result is not None and result.face_present and result.landmarks:
        pixels = [
            _landmark_pixel(pt, width, height, mirror=options.mirror) for pt in result.landmarks
        ]

        if options.show_tesselation:
            _draw_connections(
                canvas,
                pixels,
                FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
                COLOR_TESSELATION,
                thickness=1,
            )

        _draw_connections(
            canvas, pixels, FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL, COLOR_OVAL, 2
        )
        _draw_connections(
            canvas,
            pixels,
            FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYEBROW,
            COLOR_EYEBROW,
            2,
        )
        _draw_connections(
            canvas,
            pixels,
            FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYEBROW,
            COLOR_EYEBROW,
            2,
        )
        _draw_connections(
            canvas, pixels, FaceLandmarksConnections.FACE_LANDMARKS_LEFT_EYE, COLOR_EYE, 2
        )
        _draw_connections(
            canvas, pixels, FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_EYE, COLOR_EYE, 2
        )
        _draw_connections(
            canvas, pixels, FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS, COLOR_IRIS, 2
        )
        _draw_connections(
            canvas, pixels, FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS, COLOR_IRIS, 2
        )
        _draw_connections(
            canvas, pixels, FaceLandmarksConnections.FACE_LANDMARKS_NOSE, COLOR_NOSE, 1
        )
        _draw_connections(
            canvas, pixels, FaceLandmarksConnections.FACE_LANDMARKS_LIPS, COLOR_LIPS, 2
        )

        if options.show_points:
            for px, py in pixels:
                cv2.circle(canvas, (px, py), 1, COLOR_POINT, -1, cv2.LINE_AA)

    _draw_hud(canvas, cam_status, vis_status, result, features, options)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Open a local webcam preview window with MediaPipe Face Landmarker overlay."
    )
    parser.add_argument("--device", default="0", help="Device index (0) or path (/dev/video0)")
    parser.add_argument("--width", type=int, default=1280, help="Requested frame width")
    parser.add_argument("--height", type=int, default=720, help="Requested frame height")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested camera FPS")
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=30.0,
        help="Target inference FPS for smooth visual preview",
    )
    parser.add_argument(
        "--model",
        default="models/face_landmarker.task",
        help="Path to MediaPipe face_landmarker.task model asset",
    )
    parser.add_argument("--sha256", default=None, help="Optional expected model SHA-256")
    parser.add_argument(
        "--no-mirror", action="store_true", help="Disable horizontal mirror flip on startup"
    )
    parser.add_argument(
        "--points", action="store_true", help="Show individual landmark dots on startup"
    )
    args = parser.parse_args()

    options = OverlayOptions(
        mirror=not args.no_mirror,
        show_tesselation=True,
        show_points=args.points,
        show_blendshapes=True,
    )

    cam = CameraCapture(
        config=CameraConfig(
            device=parse_device(args.device),
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
    )
    sampler = FrameSampler(cam, target_fps=args.sample_fps)
    worker = FaceLandmarkerWorker(
        frame_sampler=sampler,
        config=FaceLandmarkerConfig(
            model_path=args.model,
            model_sha256=args.sha256,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        ),
    )

    try:
        cam.start()
        worker.start()
    except (CameraOpenError, ModelInitializationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        worker.stop()
        cam.stop()
        return 1

    extractor = FaceFeatureExtractor()
    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)

    try:
        while True:
            captured = cam.get_latest_frame(copy_frame=True)
            if captured is None:
                time.sleep(0.01)
                key = cv2.waitKey(1) & 0xFF
            else:
                result = worker.get_latest_result()
                features = extractor.extract(result) if result is not None else None
                rendered = draw_landmarks_overlay(
                    frame_bgr=captured.frame,
                    result=result,
                    cam_status=cam.status(),
                    vis_status=worker.status(),
                    options=options,
                    features=features,
                )
                cv2.imshow(WINDOW_TITLE, rendered)
                key = cv2.waitKey(15) & 0xFF

            if key in (ord("q"), 27):  # q or Esc
                break
            if key == ord("m"):
                options.mirror = not options.mirror
            elif key == ord("t"):
                options.show_tesselation = not options.show_tesselation
            elif key == ord("p"):
                options.show_points = not options.show_points
            elif key == ord("b"):
                options.show_blendshapes = not options.show_blendshapes

            if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        worker.stop()
        cam.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
