"""Regenerate examples/cities/*.json (example paths in the bundled city maps)
and fly each one; prints a results table and writes examples/cities/results.csv.

    python tools/make_city_examples.py [--fly] [--cache DIR] [--out DIR]
"""
import argparse
import csv
import time
from pathlib import Path

from uavwindsim.cities import CITIES, city_scenario

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fly", action="store_true", help="also run MTSOS and the simulation")
    ap.add_argument("--cache", default=str(ROOT / "output" / "mtsos_cache"))
    ap.add_argument("--out", default=str(ROOT / "output" / "cities"))
    ap.add_argument("cities", nargs="*", default=list(CITIES))
    args = ap.parse_args()
    rows = []
    for key in args.cities:
        t0 = time.perf_counter()
        sc = city_scenario(key, wind_from="W", wind_speed_mps=5.0)
        path = ROOT / "examples" / "cities" / f"{key}.json"
        sc.to_json(path)
        row = {"city": key, "control_points": len(sc.control_points),
               "plan_s": round(time.perf_counter() - t0, 1), **{
                   k: sc.metadata["planner"][k] for k in ("corners", "polyline_length_m")}}
        if args.fly:
            from uavwindsim.pipeline import run_scenario
            run = run_scenario(sc, Path(args.out) / key, cache_dir=args.cache)
            m = run.metrics
            row.update({k: m.get(k) for k in (
                "termination", "time_reference_s", "time_arrival_s", "path_length_m",
                "tracking_error_max_m", "tracking_error_rms_m", "safety_clearance_min_m",
                "safety_time_in_clearance_zone_s", "limit_airspeed_ratio", "actuator_tilt_max_deg",
                "actuator_saturation_fraction")})
            row["total_s"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        print(row, flush=True)
    if args.fly:
        with open(ROOT / "examples" / "cities" / "results.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
