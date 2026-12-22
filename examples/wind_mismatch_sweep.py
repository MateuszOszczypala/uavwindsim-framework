"""Illustrative study: how robust is a minimum-time trajectory to wind error?

The MTSOS reference is planned for the nominal wind of a scenario. The vehicle
then flies it in a true wind whose speed differs from the planned one by
-50 % ... +50 % (same direction). For each case the script reports tracking
error, clearance to buildings, time in the 5 m clearance zone, the largest
airspeed relative to the limit and the thrust tilt.

    python examples/wind_mismatch_sweep.py [scenario.json] [--out results/sweep]

Default scenario: examples/warsaw_w_10mps.json (Warsaw, wind 10 m/s from W).
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from uavwindsim import Scenario, flight_metrics, plan_reference, simulate

HERE = Path(__file__).resolve().parent
FACTORS = (0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5)
COLUMNS = ("wind_factor", "true_wind_mps", "termination", "tracking_error_max_m",
           "tracking_error_rms_m", "safety_clearance_min_m", "safety_time_in_clearance_zone_s",
           "limit_airspeed_ratio", "actuator_tilt_max_deg", "actuator_saturation_fraction")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scenario", nargs="?", default=HERE / "warsaw_w_10mps.json")
    ap.add_argument("--out", default="results/wind_mismatch")
    args = ap.parse_args()
    sc = Scenario.from_json(args.scenario)
    env = sc.load_environment()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = plan_reference(sc.control_points, sc.wind_enu_mps, knots=sc.knots, limits=sc.limits,
                         settings=sc.mtsos, environment=env, cache_dir=out / "mtsos_cache")
    print(f"{sc.name}: T_ref = {ref.duration:.2f} s, planned wind "
          f"{np.linalg.norm(sc.wind_enu_mps):.1f} m/s")
    rows = []
    for k in FACTORS:
        true_wind = k * sc.wind_enu_mps
        sim = simulate(ref, sc.vehicle, sc.controller, sc.simulation,
                       true_wind_enu_mps=true_wind, environment=env)
        m = flight_metrics(sim, ref, env, sc.limits)
        row = {"wind_factor": k, "true_wind_mps": float(np.linalg.norm(true_wind)), **m}
        rows.append({c: row[c] for c in COLUMNS})
        print("  ".join(f"{c}={row[c]:.3g}" if isinstance(row[c], float) else f"{c}={row[c]}"
                        for c in COLUMNS))
    with open(out / "wind_mismatch.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"table written to {out / 'wind_mismatch.csv'}")


if __name__ == "__main__":
    main()
