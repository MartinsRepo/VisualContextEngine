# Roadmap

The roadmap is milestone-based. A milestone is complete only when its acceptance checks and tests pass.

## M0 — Architecture baseline
- [x] Define system boundary and data flow.
- [x] Define lifecycle states and session isolation.
- [x] Define initial API surface and privacy constraints.
- [ ] Review and approve architecture.

## M1 — Project foundation
- [ ] Create Python package layout and `pyproject.toml`.
- [ ] Establish supported Python version and pin tested dependencies.
- [ ] Add configuration management and structured logging.
- [ ] Add pytest, linting, formatting, and type-checking baseline.
- [ ] Add CI for unit tests and static checks.
- **Exit:** clean environment setup and passing CI without camera hardware.

## M2 — Camera service
- [x] Implement camera abstraction and OpenCV backend.
- [x] Implement capture worker with bounded latest-frame buffer.
- [x] Implement frame sampling and monotonic timestamps.
- [x] Implement deterministic stop/release and camera error handling.
- [x] Add fake camera tests.
- **Exit:** reliable start/pause/stop lifecycle with no worker or handle leaks.

## M3 — Face Landmarker
- [x] Integrate MediaPipe Tasks Face Landmarker.
- [x] Add model asset acquisition/documentation and checksum/version policy.
- [x] Support landmarks, blendshapes, and facial transformation matrix when enabled.
- [x] Handle no-face, inference failure, and model initialization errors.
- [x] Add fixture/mocked tests and a manual webcam smoke test.
- **Exit:** stable inference at configured sampling rate on target hardware.

## M4 — Feature extraction
- [x] Define normalized feature schema and coordinate conventions.
- [x] Implement approximate head orientation.
- [x] Implement eye and mouth geometric indicators.
- [x] Implement gaze-direction estimate with explicit limitations.
- [x] Select and document useful blendshape scores.
- **Exit:** deterministic unit tests with known synthetic landmark inputs.

## M5 — Temporal analysis
- [x] Implement bounded time-window storage.
- [x] Implement transition-based blink event detection.
- [x] Add head-motion and mouth-movement temporal summaries.
- [x] Handle missing samples and timestamp gaps.
- [x] Reset all temporal state on session changes.
- **Exit:** tests prove event detection is not counting every frame above a threshold.

## M6 — REST API
- [x] Implement versioned session and feature endpoints.
- [x] Add schema validation and API error model.
- [x] Add freshness/staleness semantics.
- [x] Add local token authentication and safe network defaults.
- [x] Add API integration tests with mocked camera/landmarker.
- **Exit:** API contract and OpenAPI docs match tested behavior.

## M7 — Dify integration
- [ ] Scaffold plugin using the selected Dify Plugin SDK version.
- [ ] Implement start, analysis control, status, latest features, history, and stop tools.
- [ ] Validate credentials/connectivity and surface actionable errors.
- [ ] Test plugin runtime networking to the host service.
- **Exit:** Dify agent can control the service and retrieve structured results end-to-end.

## M8 — Hardening and documentation
- [ ] Add installation/run scripts and systemd user-service option if useful.
- [ ] Document threat model, consent, data flow, and operational limits.
- [ ] Add performance and soak tests.
- [ ] Tag first usable release.
- **Exit:** repeatable setup and documented limitations.

## Later extensions (not part of first release)
- Hand Landmarker, Pose Landmarker, and object detection.
- WebSocket event delivery if polling is insufficient.
- Additional agent adapters only when there is a concrete consumer.
