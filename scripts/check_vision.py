#!/usr/bin/env python3
"""Manual webcam + MediaPipe Face Landmarker smoke test (M3).

Captures frames via V4L2, samples them at the configured target FPS, runs
MediaPipe Face Landmarker locally without displaying or saving raw images,
and prints structured landmark/blendshape telemetry.
"""

from __future__ import annotations

import argparse
import sys
import time

from visual_context_engine.camera import (
    CameraCapture,
    CameraConfig,
    CameraOpenError,
    FrameSampler,
)
from visual_context_engine.vision import (
    FaceLandmarkerConfig,
    FaceLandmarkerWorker,
    ModelInitializationError,
)


def parse_device(value: str) -> int | str:
    stripped = value.strip()
    return int(stripped) if stripped.isdigit() else stripped


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Smoke-test local V4L2 webcam + MediaPipe Face Landmarker inference."
    )
    parser.add_argument("--device", default="0", help="Device index (0) or path (/dev/video0)")
    parser.add_argument("--width", type=int, default=640, help="Requested frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested frame height")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested capture FPS")
    parser.add_argument("--sample-fps", type=float, default=10.0, help="Target inference FPS")
    parser.add_argument(
        "--model",
        default="models/face_landmarker.task",
        help="Path to MediaPipe face_landmarker.task model asset",
    )
    parser.add_argument("--sha256", default=None, help="Optional expected model SHA-256")
    parser.add_argument("--duration", type=float, default=5.0, help="Test duration in seconds")
    args = parser.parse_args()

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

    try:
        end_time = time.monotonic() + args.duration
        last_seq = -1
        while time.monotonic() < end_time:
            res = worker.get_latest_result()
            if res is not None and res.frame_sequence != last_seq:
                last_seq = res.frame_sequence
                top_bs = sorted(res.blendshapes.items(), key=lambda kv: kv[1], reverse=True)[:3]
                bs_summary = ", ".join(f"{k}={v:.2f}" for k, v in top_bs)
                print(
                    f"seq={res.frame_sequence} face={res.face_present} "
                    f"landmarks={res.landmark_count} infer={res.inference_time_ms:.1f}ms "
                    f"matrix={res.transformation_matrix is not None} "
                    f"top_blendshapes=[{bs_summary}]"
                )
            time.sleep(0.05)

        vis_status = worker.status()
        cam_status = cam.status()
        print("\n--- M3 Vision Summary ---")
        print(
            f"camera: state={cam_status.state} frames={cam_status.frame_count} "
            f"fps={cam_status.actual_fps}"
        )
        print(
            f"vision: state={vis_status.state} processed={vis_status.processed_frames} "
            f"face_frames={vis_status.faces_detected_frames} "
            f"no_face_frames={vis_status.no_face_frames} "
            f"errors={vis_status.inference_errors} "
            f"infer_fps={vis_status.inference_fps}"
        )
        if vis_status.error:
            print(f"error={vis_status.error}", file=sys.stderr)
            return 1
    finally:
        worker.stop()
        cam.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
