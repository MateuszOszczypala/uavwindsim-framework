"""Summary metrics and time-series tables of a simulated flight.

:func:`flight_metrics` condenses a :class:`~uavwindsim.simulator.SimulationResult`
into a flat, JSON-friendly dictionary with four groups:

* ``time_*``      reference time, arrival time and delay;
* ``tracking_*``  position, cross-track, along-track and velocity errors;
* ``safety_*``    clearance to obstacles, time inside the (voxel) clearance
                  zone, obstacle contact, altitude band, and the event counts,
                  durations and depths of :mod:`uavwindsim.safety`
                  (collisions, clearance-zone and altitude violations);
* ``limit_*``     the MTSOS kinematic limits checked on the *flown* motion
                  (ratios > 1 mean the limit was exceeded);
* ``actuator_*``  tilt, thrust-to-weight and saturation of the thrust command.

:func:`timeseries_table` returns all logged and derived signals as columns.
"""
from __future__ import annotations

import numpy as np

from .mtsos import KinematicLimits
from .reference import ReferenceTrajectory
from .simulator import SimulationResult


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def _time_where(mask: np.ndarray, dt: float) -> float:
    return float(np.count_nonzero(mask) * dt)


def safety_signals(sim: SimulationResult, environment) -> dict[str, np.ndarray]:
    """Clearance [m] to the nearest obstacle and voxel flags along the flight."""
    status = environment.point_status(sim.position_m)
    return {
        "clearance_m": environment.clearance(sim.position_m),
        "ref_clearance_m": environment.clearance(sim.ref_position_m),
        "in_prohibited": status["in_prohibited"],
        "in_obstacle": status["in_obstacle"],
        "inside_domain": status["inside_domain"],
        "below_min_altitude": status["below_min_altitude"],
    }


def flight_metrics(sim: SimulationResult, reference: ReferenceTrajectory,
                   environment=None, limits: KinematicLimits | None = None,
                   limit_tolerance: float = 1e-3, cruise_speed_mps: float = 2.0,
                   safety_report=None, safety_limits=None) -> dict:
    """Summary of one simulated flight (see module docstring).

    ``limit_tolerance`` is the relative margin above a limit that still counts
    as satisfied. Crab angles are evaluated only above ``cruise_speed_mps``.
    ``safety_report`` (from :func:`uavwindsim.safety.check_flight`) is computed
    with ``safety_limits`` when not given.
    """
    limits = limits or reference.limits
    d = sim.derived()
    dt = float(sim.extras.get("dt_s", np.median(np.diff(sim.time_s))))
    in_flight = sim.time_s <= reference.duration
    out: dict = {
        "termination": sim.termination,
        "time_reference_s": reference.duration,
        "time_arrival_s": sim.arrival_time_s,
        "time_delay_s": (sim.arrival_time_s - reference.duration
                         if sim.arrival_time_s is not None else None),
        "path_length_m": reference.path_length,
        "wind_planned_enu_mps": sim.planned_wind_enu_mps.tolist(),
        "wind_true_enu_mps": sim.true_wind_enu_mps.tolist(),
        "mtsos_status": reference.status,
        "tracking_error_max_m": float(d["tracking_error_m"].max()),
        "tracking_error_rms_m": _rms(d["tracking_error_m"]),
        "tracking_error_p95_m": float(np.percentile(d["tracking_error_m"], 95)),
        "tracking_cross_track_max_m": float(d["cross_track_error_m"].max()),
        "tracking_along_track_max_abs_m": float(np.abs(d["along_track_error_m"]).max()),
        "tracking_velocity_error_max_mps": float(d["velocity_error_mps"].max()),
        "tracking_final_position_error_m": float(d["tracking_error_m"][-1]),
    }
    if environment is not None:
        s = safety_signals(sim, environment)
        out.update({
            "safety_clearance_min_m": float(s["clearance_m"].min()),
            "safety_reference_clearance_min_m": float(s["ref_clearance_m"].min()),
            "safety_clearance_zone_m": float(environment.clearance_m),
            "safety_time_in_clearance_zone_s": _time_where(s["in_prohibited"], dt),
            "safety_obstacle_contact": bool(s["in_obstacle"].any()),
            "safety_obstacle_contact_time_s": sim.obstacle_contact_time_s,
            "safety_left_domain": bool((~s["inside_domain"]).any()),
            "safety_altitude_min_m": float(sim.position_m[:, 2].min()),
            "safety_time_below_min_altitude_s": _time_where(
                s["below_min_altitude"] & in_flight & (sim.time_s > 0), dt),
            "safety_altitude_max_m": float(sim.position_m[:, 2].max()),
        })
        if safety_report is None:
            from .safety import check_flight
            safety_report = check_flight(sim, environment, safety_limits)
        out.update(safety_report.metrics())
    tol = 1.0 + limit_tolerance
    checks = {
        "airspeed": (d["airspeed_mps"], limits.airspeed_max),
        "climb_speed": (np.maximum(d["vertical_speed_mps"], 0.0), limits.climb_speed),
        "descent_speed": (np.maximum(-d["vertical_speed_mps"], 0.0), limits.descent_speed),
        "tangential_accel": (np.abs(d["tangential_accel_mps2"]), limits.tangential_accel),
        "normal_accel": (d["normal_accel_mps2"], limits.normal_accel),
        "total_accel": (d["total_accel_mps2"], limits.total_accel),
        "upward_accel": (np.maximum(d["vertical_accel_mps2"], 0.0), limits.upward_accel),
        "downward_accel": (np.maximum(-d["vertical_accel_mps2"], 0.0), limits.downward_accel),
    }
    for name, (signal, limit) in checks.items():
        out[f"limit_{name}_max"] = float(signal.max())
        out[f"limit_{name}_ratio"] = float(signal.max() / limit)
        out[f"limit_{name}_time_exceeded_s"] = _time_where(signal > limit * tol, dt)
    cruise = d["ground_speed_mps"] > cruise_speed_mps
    crab = np.abs(d["crab_angle_deg"][cruise])
    out.update({
        "flight_ground_speed_max_mps": float(d["ground_speed_mps"].max()),
        "flight_airspeed_mean_mps": float(np.mean(d["airspeed_mps"][in_flight])),
        "flight_crab_angle_max_deg": float(crab.max()) if len(crab) else 0.0,
        "actuator_tilt_max_deg": float(d["tilt_deg"].max()),
        "actuator_thrust_to_weight_max": float(d["thrust_to_weight"].max()),
        "actuator_thrust_to_weight_mean": float(np.mean(d["thrust_to_weight"])),
        "actuator_saturation_time_s": _time_where(sim.saturated, dt),
        "actuator_saturation_fraction": float(np.mean(sim.saturated)),
    })
    return out


def timeseries_table(sim: SimulationResult, environment=None) -> dict[str, np.ndarray]:
    """All logged and derived signals as named 1-D columns."""
    cols: dict[str, np.ndarray] = {"time_s": sim.time_s}
    for prefix, arr in (("", sim.position_m), ("ref_", sim.ref_position_m)):
        for i, axis in enumerate("xyz"):
            cols[f"{prefix}{axis}_m"] = arr[:, i]
    for name, arr in (("v", sim.velocity_mps), ("ref_v", sim.ref_velocity_mps),
                      ("a", sim.acceleration_mps2), ("ref_a", sim.ref_acceleration_mps2),
                      ("f", sim.thrust_mps2), ("f_cmd", sim.thrust_cmd_mps2)):
        unit = "mps" if name.endswith("v") else "mps2"
        for i, axis in enumerate("xyz"):
            cols[f"{name}{axis}_{unit}"] = arr[:, i]
    cols["ref_arc_length_m"] = sim.ref_arc_length_m
    cols["saturated"] = sim.saturated.astype(int)
    cols.update(sim.derived())
    if environment is not None:
        s = safety_signals(sim, environment)
        for key in ("clearance_m", "ref_clearance_m"):
            cols[key] = s[key]
        for key in ("in_prohibited", "in_obstacle"):
            cols[key] = s[key].astype(int)
    return cols
