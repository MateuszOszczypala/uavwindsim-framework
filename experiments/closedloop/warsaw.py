"""Motivating example: ``examples/warsaw_w_10mps.json`` in the planned and in the reversed wind.

A planned and flown in the west wind; B' (= V1) the same reference in the reversed wind with the planned wind in
the controller; B (= V2) with the true wind; C (= V3) the same curve planned for the reversed wind. Writes the
values of the table and the time series of the figure. The checks at the end repeat the arguments of the text:
identical curves and controllers of B and C, the airspeed needed by the reference, the 960 m displacement.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from uavwindsim import Scenario, plan_reference, simulate

from . import config as C
from .evaluate import Curve, flight_check, limit_signals, reference_check
from .tables import write_csv

OUT = C.DATA_DIR / "warsaw"
EXAMPLE = C.ROOT.parent / "examples" / "warsaw_w_10mps.json"


def run() -> dict:
    sc = Scenario.from_json(EXAMPLE)
    env, west = sc.load_environment(), np.asarray(sc.wind_enu_mps)
    east = -west
    veh, sim_settings = sc.vehicle, sc.simulation
    ref_a = plan_reference(sc.control_points, west, knots=sc.knots, limits=sc.limits, settings=sc.mtsos, environment=env)
    ref_c = plan_reference(sc.control_points, east, knots=sc.knots, limits=sc.limits, settings=sc.mtsos, environment=env)
    planned, true = C.controller("planned"), C.controller("true")
    cases = {"A": (ref_a, true, west), "B": (ref_a, true, east), "B'": (ref_a, planned, east), "C": (ref_c, true, east)}
    curve, rows, series = Curve(ref_a.spline, ref_a.path_length), [], []
    for name, (ref, ctrl, wind) in cases.items():
        sim = simulate(ref, veh, ctrl, sim_settings, true_wind_enu_mps=wind)
        rows.append({"case": name, **flight_check(sim, ref, env, curve), **reference_check(ref, wind, veh)})
        sig = limit_signals(sim.velocity_mps, sim.acceleration_mps2, wind)
        ref_sig = limit_signals(sim.ref_velocity_mps, sim.ref_acceleration_mps2, wind)
        at = np.einsum("ij,ij->i", sim.acceleration_mps2, sim.velocity_mps) / np.maximum(np.linalg.norm(sim.velocity_mps, axis=1), 1e-9)
        ref_at = np.einsum("ij,ij->i", sim.ref_acceleration_mps2, sim.ref_unit_tangent)
        keep = slice(None, None, 2)
        series.append(pd.DataFrame({
            "case": name, "time_s": sim.time_s, "x_m": sim.position_m[:, 0], "y_m": sim.position_m[:, 1], "z_m": sim.position_m[:, 2],
            "ref_x_m": sim.ref_position_m[:, 0], "ref_y_m": sim.ref_position_m[:, 1], "ref_z_m": sim.ref_position_m[:, 2],
            "airspeed_mps": sig["airspeed"], "ref_airspeed_mps": ref_sig["airspeed"], "tangential_mps2": at, "ref_tangential_mps2": ref_at,
            "distance_m": env.signed_distance(sim.position_m),
            "tracking_error_m": np.linalg.norm(sim.position_m - sim.ref_position_m, axis=1)})[keep])
    table = pd.DataFrame(rows)
    write_csv(table, OUT / "cases.csv")
    write_csv(pd.concat(series), OUT / "series.csv.gz")
    d = ref_a.goal - ref_a.start
    reach = float(np.linalg.norm(west) and (C.limits().airspeed_max - np.linalg.norm(west)) * ref_a.duration)
    checks = {"control_points": int(len(ref_a.control_points)), "length_m": ref_a.path_length,
              "same_control_points_B_C": bool(np.array_equal(ref_a.control_points, ref_c.control_points)),
              "same_knots_B_C": bool(np.array_equal(ref_a.knots, ref_c.knots)),
              "same_controller_as_scenario": {k: getattr(sc.controller, k) == getattr(true, k) for k in C.config()["controller"]},
              "same_vehicle_as_study": veh == C.vehicle(), "same_limits_as_study": sc.limits == C.limits(),
              "mesh_step_m": sc.mtsos.max_arc_step_m, "displacement_east_m": float(d[0]),
              "reachable_east_m": reach, "minimum_time_for_displacement_s": float(d[0] / (C.limits().airspeed_max - np.linalg.norm(west)))}
    (OUT / "checks.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")
    return checks
