"""Closed-loop flight simulation of the point-mass multirotor in steady wind.

:func:`simulate` integrates the vehicle model of :mod:`uavwindsim.vehicle`
with a fixed-step fourth-order Runge-Kutta scheme. The tracking controller of
:mod:`uavwindsim.controller` runs at its own rate with a zero-order hold. The
vehicle starts hovering at the first point of the reference; the run ends
when the vehicle has reached the goal (position and speed tolerances) after
the reference time, when ``T_ref + settle_time_s`` has passed, or at ground
impact (and optionally at the first obstacle contact).

The planning wind (used by MTSOS) and the true wind (acting on the vehicle)
may differ, which allows wind-mismatch studies.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .controller import ControllerParams, TrackingController
from .reference import ReferenceTrajectory
from .vehicle import VehicleParams


@dataclass(frozen=True)
class SimulationSettings:
    """Integration and termination settings."""
    dt_s: float = 0.01                    #: integration step [s]
    settle_time_s: float = 10.0           #: time allowed after T_ref [s]
    goal_tolerance_m: float = 1.0         #: distance to the goal for arrival [m]
    goal_speed_tolerance_mps: float = 0.5 #: ground speed for arrival [m/s]
    stop_on_collision: bool = False       #: stop at the first obstacle contact

    def __post_init__(self) -> None:
        if not (self.dt_s > 0 and self.settle_time_s >= 0 and self.goal_tolerance_m > 0
                and self.goal_speed_tolerance_mps > 0):
            raise ValueError("invalid simulation settings")


@dataclass
class SimulationResult:
    """Time histories of one simulated flight (arrays of length n)."""
    time_s: np.ndarray
    position_m: np.ndarray
    velocity_mps: np.ndarray
    thrust_mps2: np.ndarray          # actual specific thrust vector f
    thrust_cmd_mps2: np.ndarray      # limited command
    thrust_raw_mps2: np.ndarray      # unlimited command
    saturated: np.ndarray
    acceleration_mps2: np.ndarray    # dv/dt of the vehicle
    ref_position_m: np.ndarray
    ref_velocity_mps: np.ndarray
    ref_acceleration_mps2: np.ndarray
    ref_unit_tangent: np.ndarray
    ref_arc_length_m: np.ndarray
    true_wind_enu_mps: np.ndarray
    planned_wind_enu_mps: np.ndarray
    reference_duration_s: float
    termination: str
    arrival_time_s: float | None
    obstacle_contact_time_s: float | None = None
    extras: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.time_s)

    # -------------------------------------------------------- derived signals
    def derived(self) -> dict[str, np.ndarray]:
        """Flight quantities derived from the state histories.

        Angles in degrees; course and heading clockwise from north. The
        heading assumes the nose points along the horizontal air velocity
        (into the relative wind); the crab (drift) angle is heading minus course.
        """
        v = self.velocity_mps
        va = v - self.true_wind_enu_mps
        f = self.thrust_mps2
        a = self.acceleration_mps2
        g = float(self.extras.get("gravity_mps2", 9.80665))
        speed = np.linalg.norm(v, axis=1)
        airspeed = np.linalg.norm(va, axis=1)
        vh = np.hypot(v[:, 0], v[:, 1])
        course = np.degrees(np.arctan2(v[:, 0], v[:, 1])) % 360.0
        heading = np.degrees(np.arctan2(va[:, 0], va[:, 1])) % 360.0
        crab = (heading - course + 180.0) % 360.0 - 180.0
        crab = np.where((vh > 0.5) & (np.hypot(va[:, 0], va[:, 1]) > 0.5), crab, 0.0)
        gamma = np.degrees(np.arctan2(v[:, 2], np.maximum(vh, 1e-12)))
        fn = np.linalg.norm(f, axis=1)
        tilt = np.degrees(np.arccos(np.clip(f[:, 2] / np.maximum(fn, 1e-12), -1.0, 1.0)))
        unit_v = v / np.maximum(speed, 1e-9)[:, None]
        a_t = np.einsum("ij,ij->i", a, unit_v)
        a_n = np.linalg.norm(a - a_t[:, None] * unit_v, axis=1)
        moving = speed > 1e-3
        a_t = np.where(moving, a_t, 0.0)
        a_n = np.where(moving, a_n, np.linalg.norm(a, axis=1))
        e = self.position_m - self.ref_position_m
        along = np.einsum("ij,ij->i", e, self.ref_unit_tangent)
        cross = np.linalg.norm(e - along[:, None] * self.ref_unit_tangent, axis=1)
        return {
            "ground_speed_mps": speed, "airspeed_mps": airspeed,
            "vertical_speed_mps": v[:, 2], "course_deg": course, "heading_deg": heading,
            "crab_angle_deg": crab, "flight_path_angle_deg": gamma,
            "tilt_deg": tilt, "thrust_to_weight": fn / g,
            "tangential_accel_mps2": a_t, "normal_accel_mps2": a_n,
            "vertical_accel_mps2": a[:, 2], "total_accel_mps2": np.linalg.norm(a, axis=1),
            "tracking_error_m": np.linalg.norm(e, axis=1), "along_track_error_m": along,
            "cross_track_error_m": cross,
            "velocity_error_mps": np.linalg.norm(v - self.ref_velocity_mps, axis=1),
            "ref_ground_speed_mps": np.linalg.norm(self.ref_velocity_mps, axis=1),
            "ref_airspeed_mps": np.where(
                self.time_s <= self.reference_duration_s,
                np.linalg.norm(self.ref_velocity_mps - self.planned_wind_enu_mps, axis=1),
                np.nan),
        }


def simulate(reference: ReferenceTrajectory, vehicle: VehicleParams | None = None,
             controller: ControllerParams | None = None,
             settings: SimulationSettings | None = None, *,
             true_wind_enu_mps=None, environment=None) -> SimulationResult:
    """Fly the MTSOS reference with the point-mass model and tracking controller.

    Parameters
    ----------
    reference:
        Output of :func:`uavwindsim.reference.plan_reference`.
    true_wind_enu_mps:
        Wind acting on the vehicle; the planning wind of ``reference`` if omitted.
    environment:
        Optional :class:`~uavwindsim.environment.VoxelMap`; with
        ``settings.stop_on_collision`` the run stops at the first obstacle contact,
        otherwise contact is only recorded.
    """
    vehicle = vehicle or VehicleParams()
    controller = controller or ControllerParams()
    settings = settings or SimulationSettings()
    w_plan = np.asarray(reference.wind_enu_mps, dtype=float)
    w_true = w_plan.copy() if true_wind_enu_mps is None else np.asarray(true_wind_enu_mps, float)
    dt = float(settings.dt_s)
    control_every = max(1, int(round(1.0 / (controller.rate_hz * dt))))
    t_end = reference.duration + settings.settle_time_s
    n_max = int(np.ceil(t_end / dt)) + 1
    times = np.arange(n_max) * dt
    ref = reference.sample(times)
    ctrl = TrackingController(controller, vehicle, w_plan, w_true)

    state = vehicle.hover_state(reference.start, w_true)
    f_cmd, f_raw, sat = state[6:9].copy(), state[6:9].copy(), False
    log_state = np.empty((n_max, 9))
    log_cmd = np.empty((n_max, 3))
    log_raw = np.empty((n_max, 3))
    log_sat = np.zeros(n_max, dtype=bool)
    log_acc = np.empty((n_max, 3))
    goal = reference.goal
    termination = "time_limit"
    arrival = None
    contact = None
    n = n_max
    for k in range(n_max):
        if k % control_every == 0:
            f_cmd, f_raw, sat = ctrl.command(state, ref["position_m"][k], ref["velocity_mps"][k],
                                             ref["acceleration_mps2"][k], dt * control_every)
        d1 = vehicle.derivative(state, f_cmd, w_true)
        log_state[k] = state
        log_cmd[k], log_raw[k], log_sat[k] = f_cmd, f_raw, sat
        log_acc[k] = d1[3:6]
        t = times[k]
        if state[2] < 0.0:
            termination, n = "ground_impact", k + 1
            break
        if environment is not None and contact is None:
            if environment.point_status(state[:3])["in_obstacle"][0]:
                contact = float(t)
                if settings.stop_on_collision:
                    termination, n = "obstacle_contact", k + 1
                    break
        if (t >= reference.duration and np.linalg.norm(state[:3] - goal) <= settings.goal_tolerance_m
                and np.linalg.norm(state[3:6]) <= settings.goal_speed_tolerance_mps):
            termination, arrival, n = "arrived", float(t), k + 1
            break
        if k == n_max - 1:
            break
        # Classical RK4 with the command held over the step.
        d2 = vehicle.derivative(state + 0.5 * dt * d1, f_cmd, w_true)
        d3 = vehicle.derivative(state + 0.5 * dt * d2, f_cmd, w_true)
        d4 = vehicle.derivative(state + dt * d3, f_cmd, w_true)
        state = state + dt / 6.0 * (d1 + 2 * d2 + 2 * d3 + d4)

    sl = slice(0, n)
    return SimulationResult(
        time_s=times[sl], position_m=log_state[sl, 0:3], velocity_mps=log_state[sl, 3:6],
        thrust_mps2=log_state[sl, 6:9], thrust_cmd_mps2=log_cmd[sl], thrust_raw_mps2=log_raw[sl],
        saturated=log_sat[sl], acceleration_mps2=log_acc[sl],
        ref_position_m=ref["position_m"][sl], ref_velocity_mps=ref["velocity_mps"][sl],
        ref_acceleration_mps2=ref["acceleration_mps2"][sl], ref_unit_tangent=ref["unit_tangent"][sl],
        ref_arc_length_m=ref["arc_length_m"][sl], true_wind_enu_mps=w_true,
        planned_wind_enu_mps=w_plan, reference_duration_s=reference.duration,
        termination=termination, arrival_time_s=arrival, obstacle_contact_time_s=contact,
        extras={"gravity_mps2": vehicle.gravity_mps2, "dt_s": dt,
                "control_period_s": dt * control_every})
