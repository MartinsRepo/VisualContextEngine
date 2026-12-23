# Models

Local vision model assets for MediaPipe Tasks live here. Binary `.task` files are git-ignored and acquired explicitly on the host.

## Official Model Asset (M3 — Face Landmarker)

| Property | Value |
|---|---|
| Model | MediaPipe Face Landmarker (`float16`, v2 with blendshapes & transformation matrix) |
| Default local path | `models/face_landmarker.task` |
| Source URL | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task` |
| Versioned URL | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` |

## Acquisition

Run the helper script from the repository root:

```bash
source .venv/bin/activate
python scripts/download_models.py
```

Or download manually:

```bash
curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## Checksum & Version Policy

1. Pin downloads to a versioned model URL (`/float16/1/face_landmarker.task`) rather than a moving tag when deploying reproducibly.
2. Compute and record the SHA-256 digest after acquisition:
   ```bash
   sha256sum models/face_landmarker.task
   ```
3. Set `VCE_VISION_MODEL_SHA256=<hex-digest>` in `.env` to enforce integrity verification before the Face Landmarker loads the model.
4. Model files remain local on the host and are never committed to Git.
