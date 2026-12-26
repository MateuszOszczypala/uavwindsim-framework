# uavwindsim

Flight simulation of B-spline UAV trajectories in 3-D urban environments with steady wind.

`uavwindsim` takes a cubic B-spline path through a voxel map of buildings, computes the
minimum-time speed profile along it with a **wind-aware MTSOS** solver (Minimum-Time Speed
Optimisation on a fixed path), and flies that reference with a **point-mass multirotor model
and a tracking controller** in a steady wind that may differ from the planning wind. Every
flight is scored for tracking accuracy, clearance to obstacles, compliance with the kinematic
limits used for planning, and actuator use, is checked for collisions with buildings and
violations of the clearance zone and the altitude band, and can be replayed in an offline 3-D
viewer.

```
B-spline path + voxel map + wind
        │
        ▼
 wind-aware MTSOS ──► minimum-time reference p(t), v(t), a(t)   (certified collision-free)
        │
        ▼
 point-mass multirotor + PID/feed-forward tracking, true wind
        │
        ▼
 metrics.json · violations.csv · timeseries.csv · viewer.html · summary.png
```

![Summary figure of one flight: the main example over central Warsaw in a 10 m/s west wind](docs/img/summary_warsaw.png)

## Features

- **Environments**: 1 m voxel maps with an obstacle mask and a clearance-zone mask (bit-packed
  `.npz`), axis-aligned boxes, or any boolean occupancy array; exact point-to-obstacle
  distances.
- **Real cities**: eight bundled 1000 × 1000 × 120 m tiles of Warsaw, London, Vienna, New York,
  Chicago, São Paulo, Singapore and Osaka built from Overture Maps building data, with a
  builder for any other place and a collision-free example path for each tile
  ([docs/cities.md](docs/cities.md)).
- **Reference**: wind-aware fixed-path MTSOS for clamped cubic B-splines with any number of
  control points. Constraints on airspeed (through the wind triangle), tangential, normal,
  total and vertical acceleration, and climb and descent rate. In `reference` mode the whole
  curve is certified against the clearance zone. The solver is solved with CasADi/IPOPT.
- **Flight model**: translational point mass with quadratic drag relative to the air, optional
  rotor drag, thrust and tilt limits, and a first-order thrust-vector lag that stands for the
  attitude and motor response. RK4 integration.
- **Controller**: PID on position with acceleration and drag feed-forward; wind estimate equal
  to the planned wind, the true wind or none; anti-windup; Routh–Hurwitz stability check.
- **Safety checks**: collisions with buildings (with penetration depth), entries into the
  clearance zone around buildings and violations of the altitude band, for the planned
  B-spline before flight and for the flown trajectory, as events with start, end, worst point
  and depth; shown in the viewer and the video ([docs/safety.md](docs/safety.md)).
- **Metrics**: arrival time vs. reference time; maximum, RMS and cross-track tracking error;
  minimum clearance and time inside the clearance zone; peak airspeed and accelerations
  relative to the planning limits; tilt, thrust-to-weight and saturation.
- **Outputs**: JSON metrics, a CSV time series of about 50 signals, a self-contained
  interactive 3-D viewer (three.js embedded, works offline) and a six-panel summary figure.
- **Flight video**: MP4 or GIF rendered frame by frame from the viewer (chase, follow, top or
  overview camera) with flight data, velocity triangle, mini-map with the wind and data
  attribution; the viewer can also record a video in the browser.
- **Reproducibility**: every run writes its resolved scenario; MTSOS solutions are cached by a
  hash of the problem; the vendored solver files are checked by SHA-256.

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/MateuszOszczypala/uavwindsim-framework
cd uavwindsim-framework
pip install -e ".[plot]"
uavwindsim check          # verifies the solver files and that IPOPT is available
```

The commands below are run from the root of the clone, which holds the example scenarios. To use
only the package in another project, install it without a clone:

```bash
pip install "uavwindsim[plot] @ git+https://github.com/MateuszOszczypala/uavwindsim-framework"
```

The package is not on PyPI. Optional extras are added in the brackets of either command, for
example `pip install -e ".[plot,video]"`:

- `video`: flight video; also needs a Chromium for Playwright, `python -m playwright install
  chromium` (an installed Chrome or Edge also works);
- `cities`: building new city maps (pyarrow, shapely, pyproj); the bundled maps load without it;
- `test`: running the tests.

The CasADi wheels on PyPI include IPOPT, so no separate solver installation is needed.

## Quick start

Command line:

```bash
uavwindsim run examples/warsaw_w_10mps.json -o results/warsaw     # ~40 s, central Warsaw, 10 m/s wind
uavwindsim run examples/cities/new_york.json -o results/new_york   # ~40 s, Midtown Manhattan
```

The main example flies the example path of the Warsaw tile (1.41 km, 5–31 m altitude) in a
10 m/s west wind: T_ref = 85.6 s, maximum tracking error 0.27 m, closest building 8.1 m. Open
`results/warsaw/viewer.html` in a browser. Add `#t=20&cam=orbit` to the address to open it at
a given time and camera.

Python:

```python
from uavwindsim import Scenario, run_scenario, simulate, flight_metrics, ControllerParams

run = run_scenario(Scenario.from_json("examples/warsaw_w_10mps.json"), "results/warsaw")
print(run.metrics["tracking_error_max_m"], run.metrics["safety_clearance_min_m"])

# Fly the same reference with a controller that does not know the wind,
# in a wind 30 % stronger than planned.
sim = simulate(run.reference, controller=ControllerParams(wind_estimate="none"),
               true_wind_enu_mps=1.3 * run.scenario.wind_enu_mps, environment=run.environment)
print(flight_metrics(sim, run.reference, run.environment)["tracking_error_max_m"])
```

More examples: [`examples/quickstart.py`](examples/quickstart.py) and
[`examples/wind_mismatch_sweep.py`](examples/wind_mismatch_sweep.py), which flies one
minimum-time trajectory in winds from 50 % to 150 % of the planned speed.

## Flight video

```bash
uavwindsim run examples/cities/warsaw.json -o results/warsaw --video      # adds flight.mp4
uavwindsim video results/warsaw -o warsaw.mp4 --camera chase --speed 4    # 1280x720, 30 fps
uavwindsim video results/warsaw -o warsaw.gif --speed 10                  # 640 px GIF
```

Frames are rendered deterministically from `viewer.html` in headless Chromium, so the video
does not depend on the speed of the machine. Cameras: `chase` (behind and above the UAV along
its smoothed course), `follow`, `top`, `overview`; `--size 1920x1080`, `--start`/`--end`,
`--exag` (tracking-error magnification, default 1 = true positions). Each frame carries the
flight data, the legend of the velocity triangle, a mini-map with north and the wind, a
progress bar and, for city maps, the required data attribution. Without Python, the
**Record video** button in `viewer.html` records the same frames in real time (MP4 in
Chrome, Edge and Safari, WebM in Firefox).

![Video frame: chase camera over Warsaw](docs/img/video_frame_warsaw.png)

## Collisions, clearance zone and altitude band

```bash
uavwindsim check-path examples/safety/collision_warsaw_direct.json   # pre-flight check of the B-spline
uavwindsim run examples/safety/collision_warsaw_direct.json -o results/warsaw_direct
```

Every run checks the planned B-spline (against arc length) and the flown trajectory (against
time) for collisions of the vehicle (a sphere of 0.5 m radius) with buildings, entries into the
5 m clearance zone and flight outside the altitude band (2–120 m for the city tiles), and writes
the events to `violations.csv`/`.json` and `path_violations.csv`/`.json` and the counts,
durations and depths to `metrics.json`. Four example scenarios in `examples/safety/` produce
each kind of violation, including a certified path that collides when flown in a wind other
than the planned one. Rules, metric keys and the numbers of the examples:
[docs/safety.md](docs/safety.md).

![Safety-check examples](docs/img/safety_examples.png)

## Scenario files

```json
{
  "name": "warsaw_W_10mps",
  "environment": {"city": "warsaw"},
  "path": {"control_points": [[19.5, 19.5, 5], "...", [979.5, 979.5, 5]]},
  "wind": {"from": "W", "speed_mps": 10},
  "true_wind": {"enu_mps": [12, 0, 0]},
  "limits": {"airspeed_max": 20, "tangential_accel": 3, "normal_accel": 5, "total_accel": 5,
             "climb_speed": 4, "descent_speed": 3, "upward_accel": 3, "downward_accel": 3},
  "mtsos": {"max_arc_step_m": 0.25, "mode": "reference"},
  "vehicle": {"mass_kg": 2.0, "max_thrust_to_weight": 2.0, "max_tilt_deg": 45},
  "controller": {"horizontal_frequency_radps": 2.0, "wind_estimate": "planned"},
  "simulation": {"dt_s": 0.01, "settle_time_s": 10},
  "safety": {"vehicle_radius_m": 0.5, "clearance_m": 5, "altitude_min_m": 2, "altitude_max_m": 120}
}
```

Only `environment` and `path` are required. Environments: `{"city": "warsaw"}` (a bundled
tile) or `{"file": "map.npz"}` (bit-packed format, see `VoxelMap.from_packed_npz`; a tile built
with `uavwindsim build-city`, or any other map in that format).
Coordinates are east, north, up in metres. All fields are documented in
[docs/scenario.md](docs/scenario.md).

## Model

The equations of the MTSOS problem, the vehicle model, the controller and the metrics are in
[docs/model.md](docs/model.md). In short:

- the reference minimises the traversal time of the fixed curve over the squared ground speed
  profile, with the airspeed bound `|V T − w| ≤ Va` from the wind triangle;
- the vehicle obeys `p̈ = f − g e_z + a_drag(ṗ − w)` with `τ ḟ = f_cmd − f` and the thrust
  envelope `T_min ≤ m|f| ≤ T_max`, tilt ≤ θ_max;
- the controller commands `f_cmd = a_r + K_p e + K_d ė + K_i ∫e + g e_z − â_drag`.

The default vehicle (2 kg, thrust-to-weight 2, tilt 45°, τ = 0.15 s, C_D·A = 0.04 m²) is a
generic illustration; replace it with identified values for a specific aircraft.

## Real-city environments

![Height maps of the eight city tiles with their example paths](docs/img/cities.png)

`uavwindsim cities` lists the tiles, `examples/cities/<key>.json` flies one, and
`uavwindsim build-city <key> --lat .. --lon ..` builds a new tile from the Overture Maps
buildings theme (anonymous S3 access). `uavwindsim city-scenario <key>` plans a
collision-free example B-spline between the tile's start and goal. Data source, height
rules, statistics and test flights: [docs/cities.md](docs/cities.md). The city maps are
licensed under ODbL 1.0 (© OpenStreetMap contributors, Overture Maps Foundation), not MIT.

## Tests

```bash
pip install -e ".[test]"
python -m pytest -q        # about 80 tests, about two minutes
```

They check the vendored solver hashes, the sampled reference against the solver's own
sampler, the kinematic limits of the reference, exact clearance and box decomposition,
reproduction of the bundled clearance masks, the thrust envelope, equilibrium, stability,
closed-loop tracking, the CLI and file outputs, city-map rasterisation and height rules, the
bundled city maps and the clearance of their example paths, and the safety checks (signed
distance, event boundaries, re-sampling between samples, altitude band, tolerance, the
outputs of a run and the CLI).

## Experiment

[`experiments/`](experiments/README.md) holds a study of 240 certified paths in the eight city models, 13 winds and
three combinations of wind knowledge. Each trajectory is judged at four levels: geometric certificate, re-check of the
reference in the true wind, closed-loop flight of this package, and closed-loop flight of the six-degree-of-freedom model
of [RotorPy](https://github.com/spencerfolk/rotorpy). The folder contains the protocol, the configuration, the results of
every flight and the scripts of all tables and figures.

## Limitations

- Cubic, clamped B-splines only (the solver's geometry bounds are derived for cubics).
- Steady, uniform, horizontal wind; no gusts or turbulence yet.
- Translational point mass; attitude dynamics are lumped into one first-order lag.
- The viewer draws obstacles as stacks of boxes from the occupancy grid.
- City tiles are LoD1 (flat roofs) on flat terrain, with some heights estimated; the example
  paths are not optimised.

## Citation and licence

See [CITATION.cff](CITATION.cff). The code is released under the MIT licence
([LICENSE](LICENSE)). The city maps in `src/uavwindsim/data/cities/` are derived from Overture
Maps data and licensed under the Open Database License 1.0
([LICENSE-DATA.md](src/uavwindsim/data/cities/LICENSE-DATA.md)); figures made from them must
credit "© OpenStreetMap contributors, Overture Maps Foundation".
three.js (MIT) is embedded in the viewer; see
[src/uavwindsim/viewer/THREE_LICENSE.txt](src/uavwindsim/viewer/THREE_LICENSE.txt).
