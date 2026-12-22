# Requirements

## 1. Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-001 | Open a configured USB camera on the host. | Must |
| FR-002 | Capture frames continuously with bounded buffering. | Must |
| FR-003 | Sample frames at a configurable inference rate. | Must |
| FR-004 | Expose explicit STOPPED, PAUSED, and ACTIVE states. | Must |
| FR-005 | Start, pause, resume, query, and stop a camera session through the API. | Must |
| FR-006 | Run MediaPipe Face Landmarker for at most one face in the first release. | Must |
| FR-007 | Extract documented head, eye, mouth, gaze-estimate, and blendshape features where supported. | Must |
| FR-008 | Distinguish no-face, stale-data, paused, and camera-error conditions. | Must |
| FR-009 | Maintain bounded session-scoped feature history. | Must |
| FR-010 | Detect temporal events using transitions and timestamps, not per-frame threshold counts. | Must |
| FR-011 | Return latest features and time-window summaries as versioned JSON. | Must |
| FR-012 | Provide Dify tools for session control and feature retrieval. | Must |
| FR-013 | Keep video frames and images out of the default Dify/LLM payload. | Must |
| FR-014 | Provide structured logs and health/readiness reporting. | Should |
| FR-015 | Support optional diagnostic landmark output, disabled by default. | Could |

## 2. Non-functional requirements

- **Local-first:** camera capture and MediaPipe inference execute on the host.
- **Bounded resources:** frame queues and history buffers have explicit limits.
- **Predictable latency:** discard obsolete frames rather than accumulating backlog.
- **Concurrency safety:** API requests must not race camera open/close or inference state.
- **Recoverability:** camera and inference failures are reported and can be cleanly stopped/restarted.
- **Portability:** keep camera, vision, feature, temporal, API, and Dify adapter layers separate.
- **Testability:** unit tests must not require a physical camera; camera and landmarker interfaces need test doubles.
- **Observability:** expose state, last successful capture/inference timestamps, processing rate, and error status.
- **Security:** default to loopback binding; protect control and data endpoints with a configurable token when accessed remotely.
- **Privacy:** no recording or persistent storage of frames by default; session history is bounded and in memory.

## 3. Initial feature definitions

All values must be documented with units and interpretation limits.

- `face_present`: whether a face was detected in the latest inference.
- `head_pose`: approximate yaw, pitch, and roll, with coordinate convention documented.
- `eye_aperture`: geometric eye-opening indicators, normalized/calibrated where feasible.
- `mouth_aperture`: geometric mouth-opening indicator.
- `gaze_direction_estimate`: approximate direction only; not a calibrated eye tracker.
- `blendshapes`: selected MediaPipe model scores, not emotion probabilities.
- `temporal_events`: event type, start/end timestamps, duration, and detector confidence/quality where meaningful.

## 4. Safety, privacy, and interpretation constraints

- Do not implement face recognition, identity matching, or cross-session identity tracking.
- Do not infer or claim emotion, intent, honesty, attention, health, or personality from facial features.
- Describe outputs as approximate visual measurements or model scores.
- Obtain informed consent before processing other people and make camera activation visible to the operator.
- Minimize retention and provide a clear stop operation that releases the camera and clears session data.
- The API must not expose raw frames in the initial release.

## 5. Acceptance criteria for the first usable release

1. The service starts without a camera and reports a healthy but stopped state.
2. A valid start request opens the selected camera and returns a new session ID.
3. Pausing leaves capture running but stops MediaPipe inference.
4. Resuming restarts inference within the same session.
5. Latest-feature requests clearly indicate whether data is fresh and whether a face is present.
6. History is bounded and contains only samples from the active session.
7. Stopping releases the camera and invalidates the session.
8. Concurrent start/stop/pause requests cannot create duplicate capture workers or leak camera handles.
9. Dify can control a session and retrieve a compact JSON summary without receiving images.
10. Automated tests cover lifecycle, stale data, no-face, temporal event transitions, and error paths using mocks.
