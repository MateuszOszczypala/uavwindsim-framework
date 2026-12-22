# Changelog

## 0.1.0 (unreleased)

Initial release.

- Wind-aware MTSOS reference on clamped cubic B-splines (vendored solver files,
  hash-checked), any number of control points.
- Voxel environments: bit-packed maps, boxes, occupancy arrays; exact box decomposition,
  clearance zones, point-to-obstacle distances and signed distance (penetration depth inside
  buildings).
- Real-city environments: eight bundled tiles (Warsaw, London, Vienna, New York, Chicago,
  São Paulo, Singapore, Osaka) built from the Overture Maps buildings theme, release
  2026-12-16.0 (ODbL 1.0); builder `uavwindsim.cities` and CLI `build-city`, `cities`,
  `city-scenario`; scenario environment `{"city": key}`.
- Example-path generator `uavwindsim.planning.plan_example_path` (A* on a coarse grid,
  shortcuts, rounded corners) and example scenarios with test flights for every city; main
  example `examples/warsaw_w_10mps.json` (example path of the Warsaw tile, 10 m/s west wind).
- Point-mass multirotor with drag relative to the air, thrust envelope and thrust-vector lag;
  PID tracking controller with acceleration and drag feed-forward.
- Safety checks (`uavwindsim.safety`): collisions with buildings, clearance-zone and
  altitude-band violations, for the planned B-spline (`check_path`, arc length) and the flown
  trajectory (`check_flight`, time), as events with interpolated start and end, worst point
  and depth; exact distances with Lipschitz-based re-sampling between samples for each
  threshold; `SafetyLimits` in the scenario (`"safety"`); `safety_*` and `path_safety_*`
  metrics; `violations.*` and `path_violations.*` outputs; CLI `check-path` and
  `run --stop-on-collision`; four example scenarios in `examples/safety/` and the figure
  `docs/img/safety_examples.png`.
- Flight metrics, CSV time series, summary figure, CLI (`check`, `run`).
- Offline 3-D viewer (three.js): buildings shaded by vertex height, charts, HUD, safety
  markers, path coloured by violation, chart bands and x-ray buildings during a collision.
- Flight video: `uavwindsim video` and `uavwindsim run --video` render MP4, GIF or WebM
  frame by frame from the viewer in headless Chromium (Playwright, FFmpeg from
  imageio-ffmpeg; extra `video`), with chase, follow, top and overview cameras and an overlay
  (flight data, velocity-triangle legend, mini-map with north and wind, progress, safety
  banners, data attribution); "Record video" button in the viewer (MediaRecorder).
