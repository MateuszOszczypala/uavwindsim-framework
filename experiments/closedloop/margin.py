"""Supplementary analysis S1 (protocol 1.1): how much tighter must the planning limits be?

The 40 paths of level L4 are planned again for the forecast wind with every acceleration limit
multiplied by ``accel`` and every speed limit (airspeed, climb, descent) by ``speed``, and flown in the
forecast wind at L3 and L4. The flights are judged against the unchanged limits. The question is the
price in flight time of a margin after which the closed loop respects the limits.
"""
from __future__ import annotations

import json
import multiprocessing as mp
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from uavwindsim import plan_reference, simulate

from . import config as C
from .evaluate import Curve, flight_check
from .geomcache import geometry_cache
from .geometry import load_paths
from .runner import _json, environment, read_log, sixdof_paths
from .tables import write_csv

SPEED = ("airspeed_max", "climb_speed", "descent_speed")


def scaled_limits(accel: float, speed: float):
    base = C.limits()
    return replace(base, **{k: v * (speed if k in SPEED else accel) for k, v in asdict(base).items()})


def key_of(path, env, accel, speed, model) -> str:
    cfg = C.config()
    return C.digest({"cp": np.asarray(path["control_points_m"]), "map": env.fingerprint(), "wind": C.forecast().enu,
                     "limits": asdict(scaled_limits(accel, speed)), "judged": cfg["limits"], "model": model,
                     "step": cfg["mtsos"]["max_arc_step_m"], "vehicle": cfg["vehicle"], "controller": cfg["controller"],
                     "simulation": cfg["simulation"], "evaluation": cfg["evaluation"],
                     "sixdof": {k: v for k, v in cfg["sixdof"].items() if k != "winds"} if model == "sixdof" else None,
                     "code": [C.code_digest(k) for k in ("solver", "flight", "evaluate", "sixdof")]})


def one_path(pid: str) -> str:
    cfg = C.config()["margin"]
    path = load_paths()[pid]
    env, wind = environment(path["city"]), C.forecast().enu
    file = C.RUN_DIR / "margin" / f"{pid}.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    done, new, curve = {r["key"] for r in read_log(file)}, 0, None
    with open(file, "a", encoding="utf-8") as fh, geometry_cache():
        for speed in cfg["speed_factors"]:
            for accel in cfg["accel_factors"]:
                models = ["pointmass"] + (["sixdof"] if speed in cfg["sixdof_speed_factors"] else [])
                keys = {m: key_of(path, env, accel, speed, m) for m in models}
                if all(k in done for k in keys.values()):
                    continue
                ref = plan_reference(np.asarray(path["control_points_m"]), wind, limits=scaled_limits(accel, speed),
                                     settings=C.mtsos_settings(), environment=env)
                curve = curve or Curve(ref.spline, ref.path_length)
                for m, key in keys.items():
                    if key in done:
                        continue
                    if m == "sixdof":
                        from .sixdof import simulate_sixdof
                        sim = simulate_sixdof(ref, C.vehicle(), C.controller("true"), C.simulation(), wind)
                    else:
                        sim = simulate(ref, C.vehicle(), C.controller("true"), C.simulation(), true_wind_enu_mps=wind)
                    row = {"key": key, "path_id": pid, "city": path["city"], "pair": path["pair"], "accel_factor": accel,
                           "speed_factor": speed, "model": m, **flight_check(sim, ref, env, curve)}
                    fh.write(json.dumps(row, default=_json) + "\n")
                    fh.flush()
                    new += 1
    return f"{pid}: {new} new"


def run(workers: int = 4) -> None:
    pids = sixdof_paths(load_paths())
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, text in enumerate(pool.imap_unordered(one_path, pids, chunksize=1), 1):
            print(f"{k}/{len(pids)} {text}", flush=True)
    collect()


def collect() -> pd.DataFrame:
    rows = [r for pid in sixdof_paths(load_paths()) for r in read_log(C.RUN_DIR / "margin" / f"{pid}.jsonl")]
    t = pd.DataFrame(rows).drop_duplicates("key", keep="last")
    t = t.sort_values(["path_id", "model", "speed_factor", "accel_factor"])
    write_csv(t, C.DATA_DIR / "trials_margin.csv.gz")
    return t
