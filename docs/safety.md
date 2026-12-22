# Safety checks: collisions, clearance zone, altitude band

`uavwindsim.safety` checks a trajectory against the buildings and the airspace limits of a
`VoxelMap`. It checks the planned B-spline before flight (`check_path`, against arc length)
and the flown positions of a simulation (`check_flight`, against time). Every run of
`run_scenario` / `uavwindsim run` does both.

![Safety-check examples](img/safety_examples.png)

*Distance to the nearest building (a, b, d) or altitude (c) against time for the four
scenarios of `examples/safety/`, with the violation events shaded. Distance axes are capped
at 30 m; negative distances are inside a building. (d) The same certified path flown in the
planned wind (dashed) and in a wind from the opposite direction (solid).*

## Rules

The thresholds come from `SafetyLimits` (scenario section `"safety"`). Unset values are taken
from the map.

| kind | violated when | depth | default threshold |
|---|---|---|---|
| `collision` | signed distance from the vehicle centre to the buildings `d < r` | `r − d` | vehicle radius `r = 0.5 m` |
| `clearance` | `d < c` (inside the zone around buildings) | `c − d` | map clearance, `c = 5 m` |
| `altitude_low` | altitude `z < z_min` | `z_min − z` | map floor, 2 m |
| `altitude_high` | `z > z_max` | `z − z_max` | map ceiling (top of the map), 120 m for city tiles |
| `outside_domain` | the centre leaves the horizontal extent of the map | 0 | – |

- `d` is the exact Euclidean distance to the nearest building box outside buildings and minus
  the penetration depth inside them (`VoxelMap.signed_distance`: distance to the nearest free
  space; the ground is solid, the air above and beside the map is free). So a centre 12 m
  inside a building gives a collision depth of 12.5 m, not just "inside".
- The vehicle is a sphere of radius `vehicle_radius_m` around the simulated point mass; a
  collision is any contact of that sphere with a building. Every collision is also a
  clearance violation.
- Violations not deeper than `tolerance_m` (1 cm) are ignored, so a flight that grazes a
  threshold within numerical noise is not reported. Set it to 0 for a strict check.
- Between two samples the distance can dip below a threshold unseen. The signed distance is
  1-Lipschitz, so this is only possible when `min(d_k, d_k+1) − |p_k+1 − p_k| / 2` is below
  the threshold. Such chords are found for the vehicle radius and the clearance separately
  (so a collision hidden on a chord whose ends are already in the clearance zone is found
  too) and re-sampled at `resample = 8` inner points. A violation between samples `ℓ` apart
  is therefore found when it is deeper than `ℓ / 18 + tolerance_m` (in general
  `ℓ / (2 (resample + 1)) + tolerance_m`).
- The B-spline is checked at 0.1 m of arc length (`check_path(step_m=...)`); the flight at the
  integration step (0.01 s).

## Events

Each maximal interval in violation of one rule is one `SafetyEvent`:

| field | meaning |
|---|---|
| `kind` | `collision`, `clearance`, `altitude_low`, `altitude_high`, `outside_domain` |
| `start`, `end`, `duration` | time [s] (flight) or arc length [m] (path); start and end are interpolated threshold crossings |
| `worst_at`, `worst_position_m` | where the depth is largest |
| `worst_value_m` | signed distance to the buildings (or altitude) at that point |
| `depth_m` | how far the rule is violated at that point |
| `inside_building` | whether the centre entered a building during the event |

## Outputs of a run

| file | content |
|---|---|
| `violations.json`, `violations.csv` | events of the flight (one CSV row per event) |
| `path_violations.json`, `path_violations.csv` | events of the B-spline before flight |
| `metrics.json` | the summary keys below, `safety_*` for the flight, `path_safety_*` for the path |
| `viewer.html` | markers at the worst points, the flown path coloured where it violates a rule, shaded intervals on the distance and altitude charts, HUD warnings, and buildings drawn translucent while the UAV is inside one |
| video frames | a banner for each violation in progress ("⚠ COLLISION · 6.5 m inside a building", "⚠ CLEARANCE ZONE · 3.4 m to a building (minimum 5 m)", "⚠ ALTITUDE · 130.0 m (maximum 120 m)"), the events on the progress bar and the mini-map, and a running count |
| `summary.png` | panel e shows the signed distance with the events shaded |

Metric keys (prefix `safety_` for the flight, `path_safety_` for the path):

- `ok` – no event of any kind;
- `min_distance_to_buildings_m` – minimum signed distance (negative: inside a building);
- `vehicle_radius_m`, `altitude_band_m`;
- for each kind `collision`, `clearance_violation`, `altitude_low`, `altitude_high`,
  `outside_domain`: `<kind>_count`, `<kind>_time_s` (path: `<kind>_length_m`),
  `<kind>_max_depth_m` and `<kind>_first` (start of the first event).

## Command line

```bash
uavwindsim check-path examples/safety/collision_warsaw_direct.json        # exit code 1 on any violation
uavwindsim check-path scenario.json --json                                 # full report
uavwindsim check-path scenario.json --radius 0.8 --clearance 10 --altitude-max 100 -o report/
uavwindsim run examples/safety/collision_warsaw_direct.json -o results/warsaw_direct
uavwindsim run scenario.json --stop-on-collision    # end the flight when the centre enters a building
```

## Python

```python
from uavwindsim import Scenario, run_scenario
from uavwindsim.safety import SafetyLimits, check_path, check_flight

sc = Scenario.from_json("examples/safety/clearance_vienna_no_zone.json")
env = sc.load_environment()
report = check_path(sc.control_points, env, knots=sc.knots,
                    limits=SafetyLimits(vehicle_radius_m=0.5, clearance_m=5.0))
print(report.summary_text())          # clearance: 16 event(s), 359.54 m, max depth 2.27 m
for e in report.events:
    print(e.kind, e.start, e.end, e.depth_m)

run = run_scenario(sc, "results/vienna")
run.safety.metrics()                  # flat safety_* dictionary of the flight
```

## Examples

`examples/safety/` holds one scenario per kind of violation; `tools/make_safety_examples.py
--fly` regenerates them and `examples/safety/results.csv`, and `tools/plot_safety.py` draws
the figure above. Default vehicle and controller, 5 m clearance zone, band 2–120 m, vehicle
radius 0.5 m.

| scenario | what it shows | pre-flight path check | flight |
|---|---|---|---|
| `collision_warsaw_direct` | direct route at 30 m from the start to the goal of the Warsaw tile, ignoring buildings (`kinematic_only`) | 4 collisions over 169.2 m of path, 7 zone entries over 337.2 m | 4 collisions, 7.29 s inside buildings, deepest 12.46 m (centre 11.96 m inside); 7 zone entries, 14.52 s |
| `clearance_vienna_no_zone` | path planned around Vienna's buildings with a 1 m margin but without the 5 m zone (`kinematic_only`) | no collision; 16 zone entries over 359.5 m | no collision; 17 zone entries, 19.67 s in the zone, closest 2.78 m (depth 2.22 m) |
| `altitude_sao_paulo` | route at 130 m over São Paulo, then a 30 m final approach at 1 m (`kinematic_only`) | above the ceiling for 1256.4 m, below the floor for 25.0 m | above 120 m for 54.85 s (up to 10.0 m), below 2 m for 4.82 s (down to 1.0 m); no building closer than 9.6 m |
| `wind_mismatch_warsaw` | the certified main example (`examples/warsaw_w_10mps.json`), planned for 10 m/s wind from the west, flown in 10 m/s wind from the east (controller wind estimate: the planned wind) | no violation | the vehicle falls behind the minimum-time reference (tracking error up to 39.9 m, cross-track 16.1 m) and cuts a corner: 2 collisions, 0.52 s in total, deepest 1.47 m (centre 0.97 m inside a building), 2 zone entries, 1.82 s |

The first three paths are flown with `mtsos.mode = "kinematic_only"`, which computes the
fastest speed profile along any curve without certifying its geometry, so only the safety
check finds the violations. In `reference` mode the solver refuses such paths. The fourth
example shows why the flown trajectory is checked as well: the path is certified, but a
minimum-time reference planned for one wind is not flyable in another.
