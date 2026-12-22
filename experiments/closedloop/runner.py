"""Resumable execution of the trial matrix.

A *position* is one cell (path, true wind, variant) of the matrix. A *trial* is one distinct
simulation. Positions whose inputs are identical (V1 = V2 = V3 in the forecast wind) point to
the same trial by its key, a digest of every input that can change the result: control points,
map, winds, limits, solver, vehicle, controller, simulation and evaluation settings, source
files and library versions. Each finished trial is appended at once to ``runs/<series>/<path>.jsonl``;
a restarted run skips the keys it finds there.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np

from uavwindsim import plan_reference, simulate
from uavwindsim.cities import load_city
from uavwindsim.reference import ReferenceTrajectory

from . import config as C
from .evaluate import Curve, flight_check, reference_check
from .geomcache import geometry_cache
from .geometry import load_paths

VARIANTS = ("V1", "V2", "V3")


# --------------------------------------------------------------------------- selection rules
def sixdof_paths(paths: dict) -> list[str]:
    """One path per start-goal pair for level L4, fixed before any flight: the index rotates
    with the city and the pair, so all six generation slots are represented."""
    cities = C.config()["cities"]
    n = C.config()["geometry"]["paths_per_pair"]
    chosen = []
    for ci, city in enumerate(cities):
        for pair in range(1, C.config()["geometry"]["pairs_per_city"] + 1):
            pid = f"{city}-p{pair}-r{(ci + pair - 1) % n + 1}"
            if pid in paths:
                chosen.append(pid)
    return chosen


def pilot_paths(paths: dict) -> list[str]:
    """The L4 path of the first pair of every city."""
    return [p for p in sixdof_paths(paths) if "-p1-" in p]


# --------------------------------------------------------------------------------- keys
@lru_cache(maxsize=2)
def environment(city: str):
    e = C.config()["evaluation"]
    env = load_city(city, altitude_min=e["altitude_min_m"], altitude_max=e["altitude_max_m"])
    value = env.fingerprint()
    env.fingerprint = lambda: value       # the masks are not modified: hash them once
    return env


@lru_cache(maxsize=1)
def _library() -> dict:
    v = C.versions()
    return {k: v[k] for k in ("numpy", "scipy", "casadi")}


def reference_key(path: dict, env, wind: np.ndarray, step: float | None = None) -> str:
    return C.digest({"cp": np.asarray(path["control_points_m"]), "map": env.fingerprint(), "wind": wind,
                     "limits": C.config()["limits"], "step": step or C.config()["mtsos"]["max_arc_step_m"],
                     "code": C.code_digest("solver"), "lib": _library()})


def trial_key(ref_key: str, estimate: np.ndarray, true: np.ndarray, model: str, dt: float | None = None) -> str:
    cfg = C.config()
    parts = {"ref": ref_key, "estimate": estimate, "true": true, "model": model, "vehicle": cfg["vehicle"],
             "controller": cfg["controller"], "simulation": cfg["simulation"], "dt": dt,
             "evaluation": cfg["evaluation"], "code": [C.code_digest("flight"), C.code_digest("evaluate")]}
    if model == "sixdof":
        parts["sixdof"] = {k: v for k, v in cfg["sixdof"].items() if k != "winds"}
        parts["code"].append(C.code_digest("sixdof"))
        parts["rotorpy"] = C.versions()["rotorpy"]
    return C.digest(parts)


def positions(path_ids, wind_ids, variants=VARIANTS):
    for pid in path_ids:
        for w in wind_ids:
            for v in variants:
                yield pid, w, v


# ----------------------------------------------------------------------------- references
def get_reference(path: dict, env, wind, log, step: float | None = None):
    """Reference from the store, or solved now (every solver call is logged). None if rejected."""
    key = reference_key(path, env, wind.enu, step)
    folder = C.RUN_DIR / "references" / path["path_id"]
    file = folder / f"{key}.npz"
    if file.exists():
        try:
            return ReferenceTrajectory.load(file), key
        except Exception:                 # interrupted write: solve again
            file.unlink()
    t0 = time.perf_counter()
    row = {"kind": "solve", "ref_key": key, "path_id": path["path_id"], "wind_id": wind.id,
           "mesh_step_m": step or C.config()["mtsos"]["max_arc_step_m"]}
    try:
        ref = plan_reference(np.asarray(path["control_points_m"]), wind.enu, limits=C.limits(),
                             settings=C.mtsos_settings(step), environment=env)
    except Exception as exc:
        log({**row, "status": "failed", "reason": f"{type(exc).__name__}: {exc}",
             "wall_s": time.perf_counter() - t0})
        return None, key
    d = ref.diagnostics
    log({**row, "status": ref.status, "wall_s": time.perf_counter() - t0, "time_reference_s": ref.duration,
         "length_m": ref.path_length, "intervals": int(d["mesh_intervals"]),
         "ipopt_iterations": d["ipopt_iterations"], "preparation_s": d["preparation_seconds"],
         "construction_s": d["construction_seconds"], "ipopt_s": d["solver_seconds"],
         "verification_s": d.get("verification_seconds"), "certificate_s": d.get("continuous_geometry_seconds"),
         "stationarity": d["stationarity"], "dual": d["dual"], "complementarity": d["complementarity"],
         "limit_ratio": d["certified_profile_max_limit_ratio"]})
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{key}.{os.getpid()}.tmp.npz"
    ref.save(tmp)
    os.replace(tmp, file)
    return ref, key


# ------------------------------------------------------------------------------ one path
def read_log(file: Path) -> list[dict]:
    """Rows of a log; an incomplete last line (interrupted write) is ignored."""
    rows = []
    if file.exists():
        for line in file.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _json(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    raise TypeError(type(v))


def run_path(job: dict) -> dict:
    """All missing trials of one path. ``job``: path, winds, variants, series, model."""
    path, series, model = job["path"], job["series"], job["model"]
    file = C.RUN_DIR / series / f"{path['path_id']}.jsonl"
    file.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read_log(file) if r["kind"] == "trial" and r["status"] != "error"}
    env = environment(path["city"])
    winds, veh, counts = C.winds(), C.vehicle(), {"new": 0, "known": 0, "error": 0}
    curve = None
    with open(file, "a", encoding="utf-8") as fh, geometry_cache():
        def log(row):
            fh.write(json.dumps(row, default=_json) + "\n")
            fh.flush()
        for _, wid, variant in positions([path["path_id"]], job["winds"], job["variants"]):
            true = winds[wid]
            profile, estimate = C.variant_winds(variant, true)
            rkey = reference_key(path, env, profile.enu)
            key = trial_key(rkey, estimate.enu, true.enu, model)
            if key in done:
                counts["known"] += 1
                continue
            row = {"kind": "trial", "key": key, "ref_key": rkey, "model": model, "path_id": path["path_id"],
                   "city": path["city"], "pair": path["pair"], "wind_id": wid, "first_variant": variant}
            try:
                ref, _ = get_reference(path, env, profile, log)
                if ref is None:
                    log({**row, "status": "no_reference"})
                    done.add(key)
                    continue
                if curve is None:
                    curve = Curve(ref.spline, ref.path_length)
                t0 = time.perf_counter()
                row.update(reference_check(ref, true.enu, veh))
                t1 = time.perf_counter()
                mode = "true" if np.array_equal(estimate.enu, true.enu) else "planned"
                if model == "sixdof":
                    from .sixdof import simulate_sixdof
                    sim = simulate_sixdof(ref, veh, C.controller(mode), C.simulation(), true.enu)
                    row.update({k: sim.extras[k] for k in ("rotor_saturation_s", "body_rate_max_radps")})
                else:
                    sim = simulate(ref, veh, C.controller(mode), C.simulation(), true_wind_enu_mps=true.enu)
                t2 = time.perf_counter()
                row.update(flight_check(sim, ref, env, curve))
                t3 = time.perf_counter()
                if model == "sixdof":     # trajectory difference to the same flight of level L3
                    low = simulate(ref, veh, C.controller(mode), C.simulation(), true_wind_enu_mps=true.enu)
                    n = min(len(low), len(sim))
                    dp = np.linalg.norm(low.position_m[:n] - sim.position_m[:n], axis=1)
                    row.update(model_distance_max_m=float(dp.max()), model_distance_rms_m=float(np.sqrt(np.mean(dp ** 2))))
                row.update(status="ok", reference_check_s=t1 - t0, simulation_s=t2 - t1, evaluation_s=t3 - t2)
                log(row)
                counts["new"] += 1
                done.add(key)
            except Exception:
                counts["error"] += 1
                log({**row, "status": "error", "reason": traceback.format_exc(limit=4)})
    return {"path_id": path["path_id"], **counts}


def run(series: str, path_ids, wind_ids, variants=VARIANTS, *, model: str = "pointmass",
        workers: int = 4) -> None:
    """Run the matrix of the given paths and winds; safe to interrupt and repeat."""
    paths = load_paths()
    jobs = [{"path": paths[p], "winds": list(wind_ids), "variants": list(variants), "series": series,
             "model": model} for p in path_ids]
    folder = C.RUN_DIR / series
    folder.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # Neighbouring jobs share a city, so a worker rarely changes its map.
    chunk = max(1, min(6, math.ceil(len(jobs) / (4 * workers))))
    if workers == 1:
        results = map(run_path, jobs)
        _consume(results, len(jobs), t0, folder)
        return
    with mp.get_context("spawn").Pool(workers) as pool:
        _consume(pool.imap_unordered(run_path, jobs, chunksize=chunk), len(jobs), t0, folder)


def _consume(results, total, t0, folder) -> None:
    for k, r in enumerate(results, 1):
        line = f"[{time.time() - t0:7.0f} s] {k}/{total} {r['path_id']}: {r['new']} new, {r['known']} known, {r['error']} errors"
        print(line, flush=True)
        with open(folder / "progress.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


# ------------------------------------------------------------------------------- status
def status(series: str, path_ids, wind_ids, variants=VARIANTS, *, model: str = "pointmass") -> dict:
    """Compare the logs with the planned matrix: positions, distinct trials, gaps, errors."""
    paths, winds = load_paths(), C.winds()
    trials, solves, errors, duplicates = {}, [], 0, 0
    for pid in path_ids:
        for r in read_log(C.RUN_DIR / series / f"{pid}.jsonl"):
            if r["kind"] == "solve":
                solves.append(r)
            elif r["status"] == "error":
                errors += 1
            else:
                duplicates += r["key"] in trials
                trials[r["key"]] = r
    pos, expected = [], set()
    for pid, wid, v in positions(path_ids, wind_ids, variants):
        env = environment(paths[pid]["city"])
        profile, estimate = C.variant_winds(v, winds[wid])
        rkey = reference_key(paths[pid], env, profile.enu)
        key = trial_key(rkey, estimate.enu, winds[wid].enu, model)
        expected.add(key)
        pos.append({"path_id": pid, "wind_id": wid, "variant": v, "key": key, "ref_key": rkey,
                    "status": trials[key]["status"] if key in trials else "missing"})
    return {"positions": pos, "trials": {k: t for k, t in trials.items() if k in expected}, "solves": solves,
            "summary": {"positions": len(pos), "distinct_trials_planned": len(expected),
                        "distinct_trials_done": len(expected & set(trials)),
                        "missing_positions": sum(p["status"] == "missing" for p in pos),
                        "no_reference": sum(p["status"] == "no_reference" for p in pos),
                        "distinct_references": len({p["ref_key"] for p in pos}),
                        "solver_calls": len(solves), "solver_failures": sum(s["status"] != "ACCEPTED" for s in solves),
                        "repeated_keys": duplicates, "error_rows": errors,
                        "stale_trials": len(set(trials) - expected)}}
