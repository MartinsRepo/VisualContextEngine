# VisualContextEngine

A local Python-based visual feature extraction service that processes a USB webcam stream with OpenCV and Google MediaPipe, exposes structured analysis data through a REST API, and makes that data available to Dify agents through a custom tool.

## Project status

**Stage:** M1–M6 implemented and verified  
**Completed milestones:** M1 (Foundation), M2 (OpenCV V4L2 Camera Capture), M3 (MediaPipe Face Landmarker), M4 (Normalized Feature Extraction), M5 (Temporal Analysis & Event Detection), M6 (Versioned REST API, Freshness Semantics & Token Auth)  
**Next milestone:** M7 (Dify Custom Tool Integration)

The first milestone focuses on a single face using MediaPipe Face Landmarker. The service runs independently of Dify; Dify requests current state and feature summaries when needed. Video frames remain local and are not sent to the LLM.

## Architecture

`USB webcam → OpenCV capture/sampling → MediaPipe Face Landmarker → feature extraction → temporal analysis → FastAPI → Dify Custom Tool → Dify agent/LLM`

See [Architecture](docs/architecture.md), [Requirements](docs/requirements.md), and [Roadmap](docs/roadmap.md).

## Initial scope

- Local USB camera capture on the host.
- Explicit camera-session lifecycle and analysis activation/pause.
- Face landmarks, blendshape scores, approximate head orientation, eye and mouth indicators.
- Time-window summaries and event detection (for example, blink events).
- REST/JSON API for current state, history, and session control.
- Dify custom tool integration.
- No image or video transmission to Dify in the initial design.

## Non-goals for the first release

- Face recognition or identity tracking.
- Emotion, intent, honesty, attention, or medical-state inference.
- Cloud video processing.
- WebSocket streaming (may be added when a concrete use case requires it).
- Hand, pose, and object detection (future extensions).

## Development environment

The initial development target is Pop!_OS/Linux with Python 3.12, a USB webcam, and a local Dify deployment. Exact dependency versions will be pinned after a clean installation and compatibility test.

## Privacy and responsible use

Process video locally and retain only the minimum numerical feature history required for the active session. Obtain informed consent before processing other people. MediaPipe scores and geometric measurements are approximate signals, not reliable evidence of a person's emotions, intentions, attention, health, or personality.

## License

To be decided.
