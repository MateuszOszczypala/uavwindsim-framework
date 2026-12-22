# Model

Coordinates are east, north, up (ENU) in metres; `e_z` is the unit vector up. The wind
`w` is steady, uniform and horizontal (`w_z = 0`).

## 1. Path

The path is a clamped cubic B-spline `r(u)`, `u ∈ [0, 1]`, with `N ≥ 4` control points and
`N + 4` knots (uniform interior knots `j/(N − 3)` unless given). Its arc length is
`s(u) = ∫₀ᵘ |r'(ξ)| dξ`, the unit tangent `T = r'/|r'|` and the curvature vector
`q = dT/ds = ((r' × r'') × r') / |r'|⁴`, with curvature `κ = |q|`.

## 2. Wind-aware minimum-time speed profile (MTSOS)

On the fixed curve, the motion is described by the ground speed `V(s) ≥ 0`. With
`x(s) = V²` the profile is linear in `s` on each mesh interval `[s_i, s_{i+1}]`
(length `h_i ≤ max_arc_step_m`), so the tangential acceleration is constant there:

    a_t,i = (x_{i+1} − x_i) / (2 h_i)

The traversal time is convex in `x`:

    T = Σ_i 2 h_i / (√x_i + √x_{i+1})          (minimised)

subject to, on every interval and at both of its nodes,

| Limit | Constraint |
|---|---|
| airspeed `Va` | `|V T − w| ≤ Va`, i.e. `V ≤ V_cap(T) = β + √(Va² − |w|² + β²)`, `β = T·w` |
| tangential acceleration `At` | `|a_t| ≤ At` |
| normal acceleration `An` | `κ x ≤ An` |
| total acceleration `A` | `a_t² + κ² x² ≤ A²` |
| climb / descent rate `Vz±` | `−Vz− ≤ V T_z ≤ Vz+` |
| vertical acceleration `Az±` | `−Az− ≤ a_t T_z + x q_z ≤ Az+` |
| rest at both ends | `x_0 = x_N = 0` |

The wind must be slower than the maximum airspeed (`|w| < Va`). The bounds of `T`, `κ`
and `q` on each interval are enclosures computed from Bernstein (Bézier) control points with
outward rounding, so the constraints hold on the whole interval, not only at nodes. In
`reference` mode the curve is also certified collision-free against the clearance-zone
voxels by exact subdivision of its Bézier pieces. The convex program is solved with
CasADi/IPOPT and then checked independently (KKT residuals, dense pointwise checks).

The solver files in `src/uavwindsim/_vendor/` are never edited and are checked by SHA-256
(`uavwindsim check`).

**Time parameterisation.** On interval `i` the speed is linear in time,
`V(t) = V_i + a_t,i (t − t_i)`, and `s(t) = s_i + (V_i + V(t))(t − t_i)/2`. The spline
parameter `u(s)` is found by Newton steps on an 8-point Gauss–Legendre arc-length integral.
The reference is then

    p_r = r(u),   v_r = V T,   a_r = a_t T + V² q.

After the final time the reference rests at the goal.

## 3. Vehicle

State: position `p`, ground velocity `v`, specific thrust vector `f` (thrust / mass).

    ṗ = v
    v̇ = f − g e_z + a_drag(v − w)
    ḟ = (f_cmd − f) / τ

    a_drag(v_a) = −(ρ / 2m) diag(C_D A_h, C_D A_h, C_D A_v) |v_a| v_a − k_r (v_a,x, v_a,y, 0)

`v_a = v − w` is the air-relative velocity. The first-order lag `τ` lumps the attitude and
motor response: a multirotor turns its thrust vector by tilting. The command is projected
onto the thrust envelope with priority on the vertical component:

    f_z ∈ [T_min/m, T_max/m],   |f_xy| ≤ min(f_z tan θ_max, √((T_max/m)² − f_z²)).

Because the envelope is convex and the lag forms convex combinations, the actual `f` stays
inside it. The run starts in hover equilibrium at the first point (`v = 0`,
`f = g e_z − a_drag(−w)`). Integration: classical RK4 with step `dt_s`.

| Parameter (default) | Meaning |
|---|---|
| `mass_kg` (2.0) | take-off mass |
| `max_thrust_to_weight` (2.0), `min_thrust_to_weight` (0.1) | thrust range |
| `max_tilt_deg` (45) | largest tilt of the thrust vector |
| `thrust_time_constant_s` (0.15) | lag `τ` |
| `drag_area_horizontal_m2` (0.04), `drag_area_vertical_m2` (0.08) | `C_D A` |
| `rotor_drag_per_s` (0) | linear rotor drag `k_r` |
| `air_density_kgpm3` (1.225), `gravity_mps2` (9.80665) | |

The defaults describe a generic 2 kg quadrotor (about 26° of tilt to hold 20 m/s airspeed)
and are illustrative only.

## 4. Controller

With `e = p_r − p`:

    a_cmd = a_r + K_p e + K_d (v_r − v) + K_i ∫ e dt
    f_cmd = sat( a_cmd + g e_z − s_d · a_drag(v − ŵ) )

`K_p = ω²`, `K_d = 2ζω` per axis (`ω` horizontal and vertical, `ζ` common). The wind estimate
`ŵ` is the planned wind (default), the true wind or zero, and `s_d` scales the controller's
drag model (`1` = perfect). The integrator is frozen while the command saturates and is
bounded by `integral_limit_mps2`. The controller runs at `rate_hz` with a zero-order hold.

`ControllerParams.check_stability(τ)` applies the Routh–Hurwitz test to the unsaturated error
dynamics `τ s⁴ + s³ + K_d s² + K_p s + K_i`:
`K_d > τ K_p` and `K_d K_p > τ K_p² + K_i`.

## 5. Flight quantities and metrics

Heading assumes the nose points along the horizontal air velocity; the crab (drift) angle is
heading minus course. The tracking error is split into along-track (`e·T_r`) and cross-track
parts. Metrics (`metrics.json`):

| Group | Keys |
|---|---|
| time | `time_reference_s`, `time_arrival_s`, `time_delay_s`, `termination` |
| tracking | `tracking_error_max_m`, `_rms_m`, `_p95_m`, `tracking_cross_track_max_m`, `tracking_along_track_max_abs_m`, `tracking_velocity_error_max_mps` |
| safety | `safety_clearance_min_m` (flown) and `safety_reference_clearance_min_m`, `safety_time_in_clearance_zone_s` (voxel zone), `safety_obstacle_contact`, `safety_left_domain`, `safety_time_below_min_altitude_s`, `safety_altitude_max_m`; events of [safety.md](safety.md): `safety_ok`, `safety_min_distance_to_buildings_m` (signed), and per kind (`collision`, `clearance_violation`, `altitude_low`, `altitude_high`, `outside_domain`) `_count`, `_time_s`, `_max_depth_m`, `_first`; the same for the planned path with prefix `path_safety_` and lengths (`_length_m`) instead of times |
| limits | `limit_<name>_max`, `limit_<name>_ratio` (> 1: exceeded), `limit_<name>_time_exceeded_s` for airspeed, climb and descent speed, tangential, normal, total, upward and downward acceleration |
| actuator | `actuator_tilt_max_deg`, `actuator_thrust_to_weight_max` / `_mean`, `actuator_saturation_time_s` / `_fraction` |

Clearance is the exact Euclidean distance from the vehicle to the nearest obstacle box. A
point can be up to `clearance + √3·voxel` from an obstacle and still lie in a voxel of the
clearance zone, because a voxel belongs to the zone when any part of it is within the
clearance.
