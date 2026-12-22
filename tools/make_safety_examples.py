"""Regenerate examples/safety/*.json: one scenario per kind of safety violation,
and fly each one; prints a results table and writes examples/safety/results.csv.

    python tools/make_safety_examples.py [--fly] [--cache DIR] [--out DIR]

``collision_warsaw_direct``  direct route at 30 m through Warsaw, ignoring buildings
``clearance_vienna_no_zone`` path planned around Vienna's buildings with a 1 m margin
                             but without the 5 m clearance zone
``altitude_sao_paulo``       route over São Paulo at 130 m (above the 120 m ceiling)
                             with a final approach at 1 m (below the 2 m floor)
``wind_mismatch_warsaw``     the certified main example (examples/warsaw_w_10mps.json),
                             planned for 10 m/s wind from the west but flown in
                             10 m/s wind from the east

The first three use ``mtsos.mode = "kinematic_only"``: the solver gives the
fastest speed profile along any curve, without certifying its geometry, so the
violations are only found by :mod:`uavwindsim.safety`. The fourth path passes
the certification; its violations come from the wind mismatch in flight.
"""
import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from uavwindsim.cities import city_metadata, load_city
from uavwindsim.environment import VoxelMap
from uavwindsim.mtsos import MTSOSSettings, meteorological_wind
from uavwindsim.planning import plan_example_path
from uavwindsim.scenario import Scenario

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "examples" / "safety"


def polyline_control_points(vertices, per_segment=3):
    """Control points on a polyline: B-spline corners are rounded inside it."""
    v = np.asarray(vertices, dtype=float)
    out = [v[0]]
    for a, b in zip(v[:-1], v[1:]):
        for f in np.linspace(0.0, 1.0, per_segment + 1)[1:]:
            out.append(a + f * (b - a))
    return np.round(np.asarray(out), 4)


def city_meta(key):
    m = city_metadata(key)
    return {"city": m["city"], "map_source": m["source"]["dataset"] + f", release {m['source']['release']}",
            "attribution": m["source"]["attribution"], "data_licence": m["source"]["licence"]}


def collision_warsaw_direct():
    m = city_metadata("warsaw")
    s, g = np.asarray(m["start_m"]), np.asarray(m["goal_m"])
    cruise = 30.0
    cp = polyline_control_points([s, [s[0], s[1], cruise], [g[0], g[1], cruise], g])
    return Scenario(
        name="collision_warsaw_direct", environment={"city": "warsaw"}, control_points=cp,
        wind_enu_mps=meteorological_wind("W", 5.0),
        mtsos=MTSOSSettings(max_arc_step_m=0.5, mode="kinematic_only"),
        metadata={**city_meta("warsaw"), "wind": {"from": "W", "speed_mps": 5.0},
                  "path": f"direct route at {cruise:g} m from the start to the goal, ignoring "
                          "buildings (kinematic_only: geometry not certified)"})


def clearance_vienna_no_zone():
    m = city_metadata("vienna")
    occupied = load_city("vienna").occupied
    no_zone = VoxelMap.from_occupancy(occupied, clearance_m=0.0, name="vienna_no_zone")
    planned = plan_example_path(no_zone, m["start_m"], m["goal_m"])
    return Scenario(
        name="clearance_vienna_no_zone", environment={"city": "vienna"},
        control_points=np.round(planned.control_points, 4),
        wind_enu_mps=meteorological_wind("W", 5.0),
        mtsos=MTSOSSettings(max_arc_step_m=0.5, mode="kinematic_only"),
        metadata={**city_meta("vienna"), "wind": {"from": "W", "speed_mps": 5.0},
                  "path": "uavwindsim.planning.plan_example_path on the buildings alone (no 5 m "
                          "clearance zone; 1 m margin), flown in the map with the 5 m zone",
                  "planner": planned.info})


def altitude_sao_paulo():
    m = city_metadata("sao_paulo")
    s, g = np.asarray(m["start_m"]), np.asarray(m["goal_m"])
    cruise, low, approach = 130.0, 1.0, 30.0
    a = g - [approach, 0.0, 0.0]
    cp = polyline_control_points([s, [s[0], s[1], cruise], [a[0], a[1], cruise], [a[0], a[1], low],
                                  [g[0], g[1], low]])
    return Scenario(
        name="altitude_sao_paulo", environment={"city": "sao_paulo"}, control_points=cp,
        wind_enu_mps=meteorological_wind("W", 5.0),
        mtsos=MTSOSSettings(max_arc_step_m=0.5, mode="kinematic_only"),
        metadata={**city_meta("sao_paulo"), "wind": {"from": "W", "speed_mps": 5.0},
                  "path": f"route above all buildings at {cruise:g} m (ceiling 120 m) and a "
                          f"{approach:g} m final approach at {low:g} m (floor 2 m)"})


def wind_mismatch_warsaw():
    base = Scenario.from_json(ROOT / "examples" / "warsaw_w_10mps.json")
    return replace(base, name="wind_mismatch_warsaw",
                   true_wind_enu_mps=meteorological_wind("E", 10.0), base_dir=FOLDER,
                   metadata={**base.metadata, "true_wind": {"from": "E", "speed_mps": 10.0},
                             "path": "certified example path of examples/warsaw_w_10mps.json, "
                                     "planned for 10 m/s wind from the west, flown in 10 m/s "
                                     "wind from the east (controller wind estimate: planned)"})


BUILDERS = {f.__name__: f for f in (collision_warsaw_direct, clearance_vienna_no_zone,
                                    altitude_sao_paulo, wind_mismatch_warsaw)}
KEYS = ("termination", "time_reference_s", "time_arrival_s", "path_length_m", "tracking_error_max_m",
        "tracking_cross_track_max_m", "safety_ok", "safety_min_distance_to_buildings_m",
        "safety_altitude_min_m", "safety_altitude_max_m",
        "safety_collision_count", "safety_collision_time_s", "safety_collision_max_depth_m",
        "safety_collision_first",
        "safety_clearance_violation_count", "safety_clearance_violation_time_s",
        "safety_clearance_violation_max_depth_m", "safety_clearance_violation_first",
        "safety_altitude_low_count", "safety_altitude_low_time_s", "safety_altitude_low_max_depth_m",
        "safety_altitude_high_count", "safety_altitude_high_time_s", "safety_altitude_high_max_depth_m",
        "path_safety_ok", "path_safety_collision_count", "path_safety_collision_length_m",
        "path_safety_clearance_violation_count", "path_safety_clearance_violation_length_m",
        "path_safety_altitude_low_length_m", "path_safety_altitude_high_length_m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fly", action="store_true", help="also run MTSOS and the simulation")
    ap.add_argument("--cache", default=str(ROOT / "output" / "mtsos_cache"))
    ap.add_argument("--out", default=str(ROOT / "output" / "safety"))
    ap.add_argument("examples", nargs="*", default=list(BUILDERS))
    args = ap.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in args.examples:
        t0 = time.perf_counter()
        sc = BUILDERS[key]()
        path = FOLDER / f"{key}.json"
        sc.to_json(path)
        sc = Scenario.from_json(path)          # fly exactly what the file holds
        row = {"example": key, "control_points": len(sc.control_points)}
        if args.fly:
            from uavwindsim.pipeline import run_scenario
            run = run_scenario(sc, Path(args.out) / key, cache_dir=args.cache)
            row.update({k: run.metrics.get(k) for k in KEYS})
            row["total_s"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        print(row, flush=True)
    if args.fly:
        with open(FOLDER / "results.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
