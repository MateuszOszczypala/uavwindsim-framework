"""Cost of every stage, measured in one process on an otherwise idle machine.

``python -m closedloop bench`` times the pilot paths: route search and smoothing, certificate, reference
(first solve of a path and a further wind of the same path), reading a stored reference, L2 check, L3 and L4
from the reference in memory to the metrics, writing one result, viewer and figure. The first repetition of every
stage warms up caches and is reported separately as ``cold``. Repetitions of a timing are not additional paths.
"""
from __future__ import annotations

import json
import os
import platform
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from uavwindsim import plan_reference, simulate
from uavwindsim.cities import load_city
from uavwindsim.reference import ReferenceTrajectory

from . import config as C
from .evaluate import Curve, flight_check, limit_metrics, reference_check
from .geomcache import geometry_cache
from .geometry import CityGeometry, load_paths
from .linear import predict
from .runner import pilot_paths
from .tables import write_csv

OUT = C.DATA_DIR / "timing"


def _timed(rows, key, stage, function, repeat=3):
    result = None
    for k in range(repeat):
        t0 = time.perf_counter()
        result = function()
        rows.append({**key, "stage": stage, "repetition": k, "seconds": time.perf_counter() - t0})
    return result


def machine() -> dict:
    model = next((line.split(":")[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    return {**C.versions(), "cpu": model, "logical_cpus": os.cpu_count(), "memory_gib": round(memory, 1), "processes": 1,
            "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
            "load_average_at_start": os.getloadavg()}


def run(repeat: int = 3) -> pd.DataFrame:
    from .sixdof import simulate_sixdof
    info, rows = machine(), []
    veh, settings, forecast = C.vehicle(), C.simulation(), C.forecast().enu
    other = C.winds()["D180"].enu
    for pid in pilot_paths(load_paths()):
        path = load_paths()[pid]
        key = {"path_id": pid, "length_m": path["length_m"]}
        e = C.config()["evaluation"]
        env = _timed(rows, key, "map_load", lambda: load_city(path["city"], altitude_min=e["altitude_min_m"],
                                                              altitude_max=e["altitude_max_m"]), 1)
        geo = CityGeometry(path["city"])
        prm = {k: path[k] for k in ("via", "margin_m", "vertical_weight", "corner_m", "ceiling_m")}
        start, goal = np.asarray(path["start_m"]), np.asarray(path["goal_m"])
        cp = np.asarray(path["control_points_m"])

        def route():
            w, _ = geo.route(start, goal, {**prm, "via": False}, np.random.default_rng(0))
            return geo.smooth(w, prm)
        _timed(rows, key, "route_and_smoothing", route, repeat)
        _timed(rows, key, "certificate", lambda: geo.certify(cp), repeat)
        _timed(rows, key, "safety_index", lambda: env.signed_distance(cp), 1)

        def solve(wind):
            return plan_reference(cp, wind, limits=C.limits(), settings=C.mtsos_settings(), environment=env)
        ref = _timed(rows, key, "reference_plain", lambda: solve(forecast), repeat)
        for part in ("preparation", "construction", "solver", "verification"):
            rows.append({**key, "stage": f"reference_plain:{part}", "repetition": repeat - 1,
                         "seconds": ref.diagnostics.get(f"{part}_seconds")})
        with geometry_cache():
            solve(forecast)
            _timed(rows, key, "reference_further_wind", lambda: solve(other), repeat)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "ref.npz"
            _timed(rows, key, "reference_write", lambda: ref.save(file), repeat)
            _timed(rows, key, "reference_read", lambda: ReferenceTrajectory.load(file), repeat)
            curve = _timed(rows, key, "curve_index", lambda: Curve(ref.spline, ref.path_length), repeat)
            _timed(rows, key, "l2_check", lambda: reference_check(ref, other, veh), repeat)

            def linear():
                p = predict(ref, other, forecast, settings.dt_s)
                limit_metrics(p["velocity_mps"], p["acceleration_mps2"], other, settings.dt_s)
            _timed(rows, key, "linear_prediction", linear, repeat)
            ctrl = C.controller("true")
            sims = {}

            def pointmass(r, v, c, st, wind):
                return simulate(r, v, c, st, true_wind_enu_mps=wind)
            for level, fly in (("l3", pointmass), ("l4", simulate_sixdof)):
                sims[level] = _timed(rows, key, f"{level}_simulation", lambda: fly(ref, veh, ctrl, settings, forecast), repeat)
                m = _timed(rows, key, f"{level}_metrics", lambda: flight_check(sims[level], ref, env, curve), repeat)
                _timed(rows, key, f"{level}_total", lambda: flight_check(fly(ref, veh, ctrl, settings, forecast), ref, env, curve), repeat)
                rows.append({**key, "stage": f"{level}_samples", "repetition": 0, "seconds": len(sims[level])})

            def store():
                with open(Path(tmp) / "log.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(m, default=float) + "\n")
                    fh.flush()
            _timed(rows, key, "result_write", store, repeat)
            if pid.startswith("warsaw"):
                from uavwindsim import Scenario, run_scenario
                from uavwindsim.pipeline import write_outputs
                sc = Scenario(name="bench", environment={"city": path["city"]}, control_points=cp, wind_enu_mps=forecast,
                              limits=C.limits(), mtsos=C.mtsos_settings())
                done = run_scenario(sc, Path(tmp) / "out", environment=env, viewer=False, figure=False)
                _timed(rows, key, "viewer_figure_and_files", lambda: write_outputs(done), repeat)
        print(pid, flush=True)
    info["peak_memory_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    info["load_average_at_end"] = os.getloadavg()
    table = pd.DataFrame(rows)
    write_csv(table, OUT / "stages.csv")
    (OUT / "machine.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return table
