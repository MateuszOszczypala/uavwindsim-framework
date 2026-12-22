# Scenario file reference

A scenario is a JSON object. Relative file names are resolved against the scenario file's
folder. Unknown keys inside a section are rejected, so typos do not pass silently.

## `name` (string)
Label used in outputs and the viewer.

## `environment` (required)

One of:

| Form | Keys |
|---|---|
| bundled city tile | `{"city": "warsaw"}` (keys in [cities.md](cities.md)) |
| bit-packed file | `{"file": "map.npz", "origin_m": [0, 0, 0], "name": "..."}` |
| boxes | `{"boxes": [[x0, y0, z0, x1, y1, z1], ...], "domain_m": [X, Y, Z], "voxel_size_m": 1, "clearance_m": 5, "origin_m": [0, 0, 0]}` |

Common optional keys: `altitude_min_m` (default 2) and `altitude_max_m` (default: top of the
domain).

The bit-packed format (`urban_packed_v1`) stores `occupied_packed` and `prohibited_packed`
(one bit per voxel, little-endian bit order, array order `[z, y, x]`), `shape_zyx`,
`voxel_size_m` and `clearance_m`. Other grids can be built in Python with
`VoxelMap.from_occupancy(array_xyz, clearance_m=...)`.

## `path` (required)

| Key | Meaning |
|---|---|
| `control_points` | list of `[x, y, z]` (at least 4) |
| `control_points_csv` | alternative: CSV with columns `x_m, y_m, z_m` |
| `knots` | optional `N + 4` clamped knots; uniform if omitted |

The first and last control points are the start and goal.

## `wind`, `true_wind`

`{"from": "W", "speed_mps": 10}` (compass point or degrees clockwise from north that the wind
comes from) or `{"enu_mps": [10, 0, 0]}`. `wind` is used for planning; `true_wind` acts on
the vehicle and defaults to `wind`.

## `limits` — `KinematicLimits`

`airspeed_max` 20, `tangential_accel` 3, `normal_accel` 5, `total_accel` 5, `climb_speed` 4,
`descent_speed` 3, `upward_accel` 3, `downward_accel` 3 (m/s, m/s²).

## `mtsos` — `MTSOSSettings`

`max_arc_step_m` (0.25), `mode` (`"reference"` or `"kinematic_only"`),
`overrides` (dict of further solver settings, e.g. `{"ipopt_max_iter": 5000}`).

## `vehicle` — `VehicleParams`

`mass_kg`, `max_thrust_to_weight`, `min_thrust_to_weight`, `max_tilt_deg`,
`thrust_time_constant_s`, `drag_area_horizontal_m2`, `drag_area_vertical_m2`,
`rotor_drag_per_s`, `air_density_kgpm3`, `gravity_mps2`. See [model.md](model.md).

## `controller` — `ControllerParams`

`horizontal_frequency_radps` (2.0), `vertical_frequency_radps` (2.5), `damping_ratio` (0.9),
`integral_gain` (0.5), `integral_limit_mps2` (2.0), `acceleration_feedforward` (true),
`drag_compensation` (true), `wind_estimate` (`"planned"`, `"true"`, `"none"`),
`drag_model_scale` (1.0), `rate_hz` (100).

## `simulation` — `SimulationSettings`

`dt_s` (0.01), `settle_time_s` (10), `goal_tolerance_m` (1.0), `goal_speed_tolerance_mps`
(0.5), `stop_on_collision` (false; ends the flight when the centre enters an obstacle voxel).

## `safety` — `SafetyLimits`

`vehicle_radius_m` (0.5), `clearance_m` (null: the map's, 5 m), `altitude_min_m` (null: the
map's, 2 m), `altitude_max_m` (null: the map's ceiling, the top of the map), `tolerance_m`
(0.01), `resample` (8). See [safety.md](safety.md).

## `metadata`
Free-form dictionary copied to the outputs.
