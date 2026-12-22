"""Quick start: plan and fly one B-spline trajectory with the Python API.

Run from the repository root:

    python examples/quickstart.py

The scenario is the main example: a 1.4 km path through central Warsaw in a
10 m/s west wind (examples/warsaw_w_10mps.json). The first run solves the
MTSOS problem (about half a minute); later runs reuse the cached solution.
Outputs go to results/quickstart/ (open viewer.html in a browser).
"""
from pathlib import Path

import numpy as np

from uavwindsim import (ControllerParams, Scenario, flight_metrics, plan_reference,
                        run_scenario, simulate)

HERE = Path(__file__).resolve().parent

# 1. Everything at once: MTSOS reference, closed-loop flight, metrics, files.
scenario = Scenario.from_json(HERE / "warsaw_w_10mps.json")
run = run_scenario(scenario, "results/quickstart", cache_dir="results/quickstart/mtsos_cache",
                   verbose=True)
print(f"T_ref = {run.reference.duration:.2f} s, "
      f"max tracking error = {run.metrics['tracking_error_max_m']:.3f} m")

# 2. Step by step, reusing the map and the reference.
env = run.environment
ref = plan_reference(scenario.control_points, scenario.wind_enu_mps,
                     limits=scenario.limits, settings=scenario.mtsos,
                     environment=env, cache_dir="results/quickstart/mtsos_cache")
state = ref.sample(np.array([0.0, 5.0, 10.0]))
print("reference ground speed at t = 0, 5, 10 s:", np.round(state["ground_speed_mps"], 2))

# Same reference, but the controller does not know the wind.
blind = simulate(ref, scenario.vehicle, ControllerParams(wind_estimate="none"),
                 scenario.simulation, environment=env)
m = flight_metrics(blind, ref, env)
print(f"wind unknown to the controller: max tracking error = {m['tracking_error_max_m']:.3f} m")
