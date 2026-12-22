# Architecture

## 1. Purpose

VisualContextEngine is a local visual-processing service. It turns a live USB-camera stream into compact, time-aware numerical features that an agent can request through an API. The vision service is independent of Dify; Dify is the first consumer, not the owner of the camera or processing lifecycle.

## 2. System overview

```text
USB webcam
   |
   v
OpenCV capture -- frame sampling
   |
   v
MediaPipe Face Landmarker
   |
   v
Feature extraction
   |
   v
Temporal analysis / event detection
   |
   v
FastAPI REST service (JSON)
   |
   v
Dify Custom Tool
   |
   v
Dify agent / LLM
```

Frames and inference stay on the host. The initial API exposes numerical features and summaries only; it does not expose a frame or image endpoint.

## 3. Component responsibilities

### Camera capture
- Owns the OpenCV VideoCapture resource.
- Opens the configured camera device and validates that frames can be read.
- Runs capture independently of API request handling.
- Applies bounded buffering so slow inference cannot create an unbounded frame queue.
- Releases the camera deterministically on stop and on errors.

### Frame sampler
- Selects frames for inference at a configurable target rate.
- Drops obsolete frames rather than building latency.
- Attaches monotonic capture timestamps and sequence numbers.

### MediaPipe Face Landmarker
- Runs in video/live-stream mode as appropriate for the selected MediaPipe Tasks API.
- Initially processes at most one face.
- Uses landmarks and optional blendshape and facial transformation matrix outputs.
- Reports no-face and inference-error states explicitly.
- Landmark count is treated as model/configuration-dependent (468/478-style topology); consumers must not hard-code an assumed count.

### Feature extraction
Produces normalized, documented features rather than forwarding the full landmark array by default:
- approximate head orientation;
- eye aperture indicators and left/right values;
- mouth aperture and selected mouth movement indicators;
- approximate gaze direction, clearly marked as an estimate;
- selected blendshape scores;
- face-presence and feature-quality indicators.

Raw landmarks may be retained behind an explicit diagnostic option, but are not part of the default agent payload.

### Temporal analysis
- Maintains a bounded, session-scoped time window.
- Uses capture timestamps, not API polling time, for temporal calculations.
- Detects transitions/events (for example, a blink event) rather than counting every frame above a threshold.
- Produces windowed aggregates, change indicators, and event timestamps.
- Resets state on a new session and never mixes samples from different sessions.

### REST API
FastAPI exposes lifecycle controls and read-only analysis queries. API handlers must not perform camera capture or MediaPipe inference synchronously.

### Dify Custom Tool
The plugin is an adapter: it validates inputs, calls the local service, and returns concise structured JSON. It must not open the camera or implement a second vision pipeline.

## 4. Lifecycle and concurrency model

The service has one camera session at a time and three externally visible states:

- `STOPPED`: camera closed; no capture or inference.
- `PAUSED`: camera open and frames captured; MediaPipe inference disabled.
- `ACTIVE`: camera open and inference enabled.

Starting creates a new opaque `session_id`. Every result and history response carries that ID. A client can reject data from an earlier session. Pause/resume changes analysis state without creating a new session. Stop closes the camera, clears session-scoped temporal state, and invalidates the session.

The capture loop and inference loop must have explicit ownership and shutdown behavior. Use bounded waits/timeouts and ensure that a blocked camera read cannot make API shutdown hang indefinitely. Protect shared state with well-defined locks or a single-writer data model; do not hold locks while doing camera I/O or inference.

## 5. Initial API contract

Proposed endpoints (the exact schemas are defined during implementation):

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and readiness |
| POST | `/v1/sessions` | Open camera and create session |
| POST | `/v1/sessions/{session_id}/analysis` | Enable or pause inference |
| GET | `/v1/sessions/{session_id}` | Session/camera/analysis state |
| GET | `/v1/sessions/{session_id}/features/latest` | Latest feature snapshot |
| GET | `/v1/sessions/{session_id}/features/history` | Bounded time-window history/summary |
| DELETE | `/v1/sessions/{session_id}` | Stop and release camera |

Responses include `session_id`, capture timestamp, sequence number, analysis state, face-presence status, and a schema version. If no fresh sample is available, the API reports that explicitly instead of presenting stale values as current.

Authentication is required for non-health endpoints when the service is reachable beyond loopback. The first local development setup should bind to loopback unless remote/container access is deliberately configured.

## 6. Data flow and payload principles

- Dify polls on demand; the agent is not invoked for every frame.
- Return a compact current snapshot by default.
- History queries specify a bounded time window and maximum sample/event count.
- Every payload identifies its session and measurement time.
- Missing face, stale sample, paused analysis, and camera failure are distinct conditions.
- Include units, normalization ranges, and feature definitions in the API schema/docs.
- Do not label geometric features as emotions or psychological states.

## 7. Deployment boundary

The first deployment is a Python process on the Pop!_OS host with direct access to the USB camera. Dify may run in Docker. Container-to-host routing and authentication will be configured explicitly; do not assume that `localhost` inside a plugin container refers to the host. A host-gateway mapping or another deliberate network arrangement may be needed.

## 8. Extension points

Keep processors and feature extractors modular so hand, pose, and object tasks can be added later. Keep the REST contract versioned. Do not introduce a message bus, eCAL, Protobuf, or WebSocket until a real consumer or throughput requirement justifies it.
