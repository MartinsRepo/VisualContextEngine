#!/usr/bin/env python3
"""Manual V4L2 webcam smoke test script for M2 verification.

Captures frames for a few seconds via CameraCapture + FrameSampler without
displaying or saving raw images, then prints structured telemetry and releases
the device cleanly.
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


def parse_device(value: str) -> int | str:
    stripped = value.strip()
    return int(stripped) if stripped.isdigit() else stripped


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test local V4L2 webcam capture.")
    parser.add_argument("--device", default="0", help="Device index (0) or path (/dev/video0)")
    parser.add_argument("--width", type=int, default=640, help="Requested frame width")
    parser.add_argument("--height", type=int, default=480, help="Requested frame height")
    parser.add_argument("--fps", type=float, default=30.0, help="Requested capture FPS")
    parser.add_argument(
        "--sample-fps", type=float, default=10.0, help="Downstream FrameSampler target FPS"
    )
    parser.add_argument("--duration", type=float, default=5.0, help="Capture duration in seconds")
    args = parser.parse_args()

    config = CameraConfig(
        device=parse_device(args.device),
        width=args.width,
        height=args.height,
        fps=args.fps,
    )
    capture = CameraCapture(config=config)
    sampler = FrameSampler(capture, target_fps=args.sample_fps)

    try:
        capture.start()
    except CameraOpenError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        end_time = time.monotonic() + args.duration
        while time.monotonic() < end_time:
            sampled = sampler.sample()
            if sampled is not None:
                print(
                    f"sampled seq={sampled.sequence} "
                    f"size={sampled.width}x{sampled.height} "
                    f"ts={sampled.captured_at.isoformat()}"
                )
            time.sleep(0.02)

        cam_status = capture.status()
        sampler_stats = sampler.stats()
        print("\n--- Capture Summary ---")
        print(f"state={cam_status.state} device={cam_status.device!r}")
        print(
            f"frames={cam_status.frame_count} dropped={cam_status.dropped_frames} "
            f"overwritten={cam_status.overwritten_frames} actual_fps={cam_status.actual_fps}"
        )
        print(
            f"sampled={sampler_stats.sampled_frames} skipped={sampler_stats.skipped_frames} "
            f"target_fps={sampler_stats.target_fps}"
        )
        if cam_status.error:
            print(f"error={cam_status.error}", file=sys.stderr)
            return 1
    finally:
        capture.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
