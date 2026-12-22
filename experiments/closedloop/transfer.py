"""Supplementary analysis S4 (protocol 1.2): does a planning margin hold at L4 on other paths and in other winds?

Forty paths that were never flown at level L4, one per start-goal pair, are planned with two of the margins of
analysis S1 and flown at L3 and L4 in the forecast wind and in two winds with a wrong direction, as V1 (profile and
controller keep the forecast) and V3 (both use the true wind). All flights are judged against the unchanged limits.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time
from dataclasses import asdict

import numpy as np
import pandas as pd

from uavwindsim import plan_reference, simulate

from . import config as C
from .evaluate import Curve, flight_check, reference_check
from .geomcache import geometry_cache
from .geometry import load_paths
from .margin import scaled_limits
from .runner import _json, environment, read_log
from .tables import write_csv

MODELS = ("pointmass", "sixdof")


def transfer_paths(paths: dict) -> list[str]:
    """One path per start-goal pair: the rule of level L4 with the index moved by ``path_index_shift``."""
    cfg, chosen = C.config(), []
    n, shift = cfg["geometry"]["paths_per_pair"], cfg["transfer"]["path_index_shift"]
    for ci, city in enumerate(cfg["cities"]):
        for pair in range(1, cfg["geometry"]["pairs_per_city"] + 1):
            pid = f"{city}-p{pair}-r{(ci + pair - 1 + shift) % n + 1}"
            if pid in paths:
                chosen.append(pid)
    return chosen


def flights() -> list[tuple[str, str]]:
    """Distinct (profile wind, true wind) pairs with their variant; V1 and V3 coincide in the forecast wind."""
    f, cfg = C.forecast().id, C.config()["transfer"]
    return [(w, v) for w in cfg["winds"] for v in (cfg["variants"][:1] if w == f else cfg["variants"])]


def key_of(path, env, accel, speed, wind_id, variant, model) -> str:
    cfg, true = C.config(), C.winds()[wind_id]
    profile, estimate = C.variant_winds(variant, true)
    return C.digest({"cp": np.asarray(path["control_points_m"]), "map": env.fingerprint(), "profile": profile.enu,
                     "estimate": estimate.enu, "true": true.enu, "limits": asdict(scaled_limits(accel, speed)),
                     "judged": cfg["limits"], "model": model, "step": cfg["mtsos"]["max_arc_step_m"],
                     "vehicle": cfg["vehicle"], "controller": cfg["controller"], "simulation": cfg["simulation"],
                     "evaluation": cfg["evaluation"],
                     "sixdof": {k: v for k, v in cfg["sixdof"].items() if k != "winds"} if model == "sixdof" else None,
                     "code": [C.code_digest(k) for k in ("solver", "flight", "evaluate", "sixdof")]})


def fly(ref, wind, mode: str, model: str):
    if model == "sixdof":
        from .sixdof import simulate_sixdof
        return simulate_sixdof(ref, C.vehicle(), C.controller(mode), C.simulation(), wind)
    return simulate(ref, C.vehicle(), C.controller(mode), C.simulation(), true_wind_enu_mps=wind)


def one_path(pid: str) -> str:
    cfg, path = C.config()["transfer"], load_paths()[pid]
    env, winds = environment(path["city"]), C.winds()
    file = C.RUN_DIR / "transfer" / f"{pid}.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    done, new, curve = {r["key"] for r in read_log(file)}, 0, None
    with open(file, "a", encoding="utf-8") as fh, geometry_cache():
        for accel in cfg["accel_factors"]:
            refs: dict[str, object] = {}
            for wid, variant in flights():
                keys = {m: key_of(path, env, accel, cfg["speed_factor"], wid, variant, m) for m in MODELS}
                if all(k in done for k in keys.values()):
                    continue
                true = winds[wid]
                profile, estimate = C.variant_winds(variant, true)
                if profile.id not in refs:
                    refs[profile.id] = plan_reference(np.asarray(path["control_points_m"]), profile.enu,
                                                      limits=scaled_limits(accel, cfg["speed_factor"]),
                                                      settings=C.mtsos_settings(), environment=env)
                ref = refs[profile.id]
                curve = curve or Curve(ref.spline, ref.path_length)
                mode = "true" if np.array_equal(estimate.enu, true.enu) else "planned"
                l2 = reference_check(ref, true.enu, C.vehicle())
                for m, key in keys.items():
                    if key in done:
                        continue
                    t0 = time.perf_counter()
                    sim = fly(ref, true.enu, mode, m)
                    row = {"key": key, "path_id": pid, "city": path["city"], "pair": path["pair"], "wind_id": wid,
                           "variant": variant, "accel_factor": accel, "speed_factor": cfg["speed_factor"], "model": m,
                           **l2, **flight_check(sim, ref, env, curve), "seconds": time.perf_counter() - t0}
                    if m == "sixdof":
                        row["rotor_saturation_s"] = sim.extras["rotor_saturation_s"]
                    fh.write(json.dumps(row, default=_json) + "\n")
                    fh.flush()
                    new += 1
    return f"{pid}: {new} new"


def run(workers: int = 4) -> None:
    pids, t0 = transfer_paths(load_paths()), time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for k, text in enumerate(pool.imap_unordered(one_path, pids, chunksize=1), 1):
            print(f"[{time.time() - t0:6.0f} s] {k}/{len(pids)} {text}", flush=True)
    collect()


def collect() -> pd.DataFrame:
    rows = [r for pid in transfer_paths(load_paths()) for r in read_log(C.RUN_DIR / "transfer" / f"{pid}.jsonl")]
    t = pd.DataFrame(rows).drop_duplicates("key", keep="last")
    t = t.sort_values(["path_id", "model", "accel_factor", "wind_id", "variant"])
    write_csv(t, C.DATA_DIR / "trials_transfer.csv.gz")
    return t
