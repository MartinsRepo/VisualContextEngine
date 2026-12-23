#!/usr/bin/env python3
"""Download and verify local MediaPipe Tasks model assets (M3)."""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_OUTPUT_PATH = Path("models/face_landmarker.task")


def compute_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a local file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_model(
    *,
    url: str = DEFAULT_MODEL_URL,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    expected_sha256: str | None = None,
    force: bool = False,
) -> tuple[Path, str]:
    """Download a model file atomically and optionally verify its SHA-256 digest."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        digest = compute_sha256(output_path)
        if expected_sha256 and digest != expected_sha256.lower():
            raise ValueError(
                f"Existing file {output_path} checksum mismatch: "
                f"expected {expected_sha256.lower()}, got {digest}"
            )
        return output_path, digest

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, tmp_path.open("wb") as target:
            while chunk := response.read(65536):
                target.write(chunk)

        digest = compute_sha256(tmp_path)
        if expected_sha256 and digest != expected_sha256.lower():
            tmp_path.unlink(missing_ok=True)
            raise ValueError(
                f"Downloaded model checksum mismatch: "
                f"expected {expected_sha256.lower()}, got {digest}"
            )

        tmp_path.replace(output_path)
        return output_path, digest
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MediaPipe Face Landmarker .task model.")
    parser.add_argument("--url", default=DEFAULT_MODEL_URL, help="Versioned model download URL")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Destination path for the model file",
    )
    parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Optional expected SHA-256 hex digest for integrity verification",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()

    try:
        path, digest = download_model(
            url=args.url,
            output_path=args.output,
            expected_sha256=args.expected_sha256,
            force=args.force,
        )
    except Exception as exc:
        print(f"ERROR: failed to download model: {exc}", file=sys.stderr)
        return 1

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Model ready: {path} ({size_mb:.2f} MB)")
    print(f"SHA-256:     {digest}")
    print(f"Pin in .env: VCE_VISION_MODEL_SHA256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
