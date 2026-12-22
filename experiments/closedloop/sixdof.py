"""Level L4: the same reference flown by the rigid-body multirotor of RotorPy.

RotorPy 3.0.0 is used unmodified. Its ``Multirotor`` integrates position, velocity, attitude,
body rates and four rotor speeds with first-order motors and body-frame parasitic drag. The
outer loop is the UAVWINDSIM tracking controller (same gains, feed-forward, thrust envelope,
100 Hz), so the wind estimate that separates V1 from V2 acts in the same way in both models.
Its output, a mass-normalised thrust vector, is passed to RotorPy's ``cmd_acc`` interface,
whose attitude loop and control allocation turn it into rotor speeds at every step.

Shared by construction: mass, gravity, thrust range, drag areas, initial position and rest,
reference samples, outer loop, stopping rules. Different by construction: attitude and motor
dynamics instead of one first-order lag, rotor-speed limits that are shared by thrust and
moments, and drag that turns with the body.

The attitude gains are fixed analytically, not tuned on routes: the closed attitude loop
``tau_m s^3 + s^2 + k_d s + k_p`` has the first-moment delay ``k_d / k_p``, which is set to
the thrust-vector lag of the point-mass model (0.15 s) with the damping ratio in the
configuration.
"""
from __future__ import annotations

import numpy as np

from uavwindsim.controller import TrackingController
from uavwindsim.simulator import SimulationResult

from .config import config


def quad_parameters(vehicle) -> dict:
    """RotorPy parameter dictionary of a symmetric X quadrotor matched to ``vehicle``."""
    c = config()["sixdof"]
    d = c["arm_m"] / np.sqrt(2.0)
    wmax = c["max_rotor_speed_radps"]
    k_eta = vehicle.mass_kg * vehicle.f_max / (4.0 * wmax ** 2)
    wn = 2.0 * c["attitude_damping_ratio"] / c["attitude_delay_s"]
    half_rho = 0.5 * vehicle.air_density_kgpm3
    ix, iy, iz = c["inertia_kgm2"]
    return {
        "mass": vehicle.mass_kg, "Ixx": ix, "Iyy": iy, "Izz": iz, "Ixy": 0.0, "Ixz": 0.0, "Iyz": 0.0,
        "num_rotors": 4, "rotor_radius": 0.12,
        "rotor_pos": {"r1": np.array([d, d, 0.0]), "r2": np.array([d, -d, 0.0]),
                      "r3": np.array([-d, -d, 0.0]), "r4": np.array([-d, d, 0.0])},
        "rotor_directions": np.array([1, -1, 1, -1]), "rI": np.zeros(3),
        "c_Dx": half_rho * vehicle.drag_area_horizontal_m2,
        "c_Dy": half_rho * vehicle.drag_area_horizontal_m2,
        "c_Dz": half_rho * vehicle.drag_area_vertical_m2,
        "k_eta": k_eta, "k_m": k_eta * c["torque_to_thrust_m"],
        "k_d": 0.0, "k_z": 0.0, "k_h": 0.0, "k_flap": 0.0,
        "tau_m": c["motor_time_constant_s"],
        "rotor_speed_min": wmax * np.sqrt(vehicle.min_thrust_to_weight / vehicle.max_thrust_to_weight),
        "rotor_speed_max": wmax, "motor_noise_std": 0.0,
        "k_w": 1.0, "k_v": 10.0, "kp_att": wn ** 2, "kd_att": 2.0 * c["attitude_damping_ratio"] * wn,
    }


def make_vehicle(vehicle, integrator: dict | None = None):
    from rotorpy.vehicles.multirotor import Multirotor
    quad = Multirotor(quad_parameters(vehicle), control_abstraction="cmd_acc", aero=True,
                      integrator_kwargs=integrator)
    # RotorPy hard-codes g = 9.81 m/s^2; use the gravity of the compared model.
    quad.g = vehicle.gravity_mps2
    quad.weight = np.array([0.0, 0.0, -quad.mass * quad.g])
    return quad


def attitude(direction: np.ndarray) -> np.ndarray:
    """Rotation matrix with body z along ``direction`` and yaw 0 (RotorPy's construction)."""
    b3 = direction / np.linalg.norm(direction)
    b2 = np.cross(b3, [1.0, 0.0, 0.0])
    b2 /= np.linalg.norm(b2)
    return np.stack([np.cross(b2, b3), b2, b3]).T


def trimmed_state(quad, position, wind) -> dict:
    """Hover at rest in wind: the thrust balances gravity and the body-frame drag."""
    from scipy.spatial.transform import Rotation
    wind = np.asarray(wind, dtype=float)
    f = np.array([0.0, 0.0, quad.mass * quad.g])
    for _ in range(200):
        r = attitude(f)
        va = r.T @ (-wind)
        new = np.array([0.0, 0.0, quad.mass * quad.g]) + r @ (np.linalg.norm(va) * (quad.drag_matrix @ va))
        if np.linalg.norm(new - f) < 1e-12:
            break
        f = new
    r = attitude(f)
    speed = np.sqrt(np.linalg.norm(f) / (4.0 * quad.k_eta))
    return {"x": np.asarray(position, dtype=float).copy(), "v": np.zeros(3),
            "q": Rotation.from_matrix(r).as_quat(), "w": np.zeros(3), "wind": wind.copy(),
            "rotor_speeds": np.full(4, speed)}


def simulate_sixdof(ref, vehicle, controller, settings, true_wind, *, step: float | None = None,
                    integrator: dict | None = None, state: dict | None = None) -> SimulationResult:
    """Fly ``ref`` with RotorPy; same logging instants and stopping rules as ``simulate``."""
    from scipy.spatial.transform import Rotation
    dt = 1.0 / controller.rate_hz                      # outer loop and logging
    h = step or config()["sixdof"]["step_s"]
    inner = int(round(dt / h))
    if abs(inner * h - dt) > 1e-12:
        raise ValueError("the outer-loop period must be a multiple of the inner step")
    w_true = np.asarray(true_wind, dtype=float)
    n_max = int(np.ceil((ref.duration + settings.settle_time_s) / dt)) + 1
    times = np.arange(n_max) * dt
    r = ref.sample(times)
    quad = make_vehicle(vehicle, integrator)
    s = state or trimmed_state(quad, ref.start, w_true)
    outer = TrackingController(controller, vehicle, ref.wind_enu_mps, w_true)
    log = {k: np.empty((n_max, 3)) for k in ("p", "v", "a", "f", "cmd", "raw", "rates")}
    sat = np.zeros(n_max, dtype=bool)
    rotor_sat = np.zeros(n_max, dtype=bool)
    goal = ref.goal
    termination, arrival, n = "time_limit", None, n_max
    for k in range(n_max):
        point = np.concatenate((s["x"], s["v"]))
        f_cmd, f_raw, limited = outer.command(point, r["position_m"][k], r["velocity_mps"][k],
                                              r["acceleration_mps2"][k], dt)
        control = {"cmd_acc": f_cmd}
        body_z = Rotation.from_quat(s["q"]).as_matrix()[:, 2]
        log["p"][k], log["v"][k], log["rates"][k] = s["x"], s["v"], s["w"]
        log["a"][k] = quad.statedot(s, control, h)["vdot"]
        log["f"][k] = body_z * quad.k_eta * float(np.sum(s["rotor_speeds"] ** 2)) / quad.mass
        log["cmd"][k], log["raw"][k], sat[k] = f_cmd, f_raw, limited
        speeds = quad.get_cmd_motor_speeds(s, control)
        rotor_sat[k] = bool(np.any((speeds > quad.rotor_speed_max * (1 + 1e-9))
                                   | (speeds < quad.rotor_speed_min * (1 - 1e-9))))
        if not np.isfinite(s["x"]).all() or np.linalg.norm(s["v"]) > 100.0:
            termination, n = "diverged", k + 1
            break
        if s["x"][2] < 0.0:
            termination, n = "ground_impact", k + 1
            break
        if (times[k] >= ref.duration and np.linalg.norm(s["x"] - goal) <= settings.goal_tolerance_m
                and np.linalg.norm(s["v"]) <= settings.goal_speed_tolerance_mps):
            termination, arrival, n = "arrived", float(times[k]), k + 1
            break
        if k == n_max - 1:
            break
        for _ in range(inner):
            s["wind"] = w_true.copy()
            s = quad.step(s, control, h)
    sl = slice(0, n)
    return SimulationResult(
        time_s=times[sl], position_m=log["p"][sl], velocity_mps=log["v"][sl], thrust_mps2=log["f"][sl],
        thrust_cmd_mps2=log["cmd"][sl], thrust_raw_mps2=log["raw"][sl], saturated=sat[sl],
        acceleration_mps2=log["a"][sl], ref_position_m=r["position_m"][sl],
        ref_velocity_mps=r["velocity_mps"][sl], ref_acceleration_mps2=r["acceleration_mps2"][sl],
        ref_unit_tangent=r["unit_tangent"][sl], ref_arc_length_m=r["arc_length_m"][sl],
        true_wind_enu_mps=w_true, planned_wind_enu_mps=np.asarray(ref.wind_enu_mps),
        reference_duration_s=ref.duration, termination=termination, arrival_time_s=arrival,
        extras={"gravity_mps2": vehicle.gravity_mps2, "dt_s": dt, "rotor_saturation_s": float(rotor_sat[sl].sum() * dt),
                "body_rate_max_radps": float(np.abs(log["rates"][sl]).max()), "body_rates": log["rates"][sl]})
