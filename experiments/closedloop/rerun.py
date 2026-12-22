"""Repetition of a part of the study in another software environment (``python -m closedloop rerun``).

Computes again, from the versioned paths and the configuration alone and without any stored reference or log: the
flights of the eight pilot paths in the four winds of L4 (L3 and L4, three variants), the flights of the series
``sixdof`` that did not arrive, and the flights of S1 with the speed factor 0.95 and the acceleration factors 0.6 and
0.5 (L3 and L4). Every flight is compared with its recorded row. Writes ``data/verification/rerun.csv`` (one row per
flight) and ``rerun.json`` (versions of the libraries and the summary). The recorded results are not changed.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd

from uavwindsim import plan_reference

from . import config as C
from .evaluate import LIMIT_NAMES, Curve, flight_check, reference_check
from .geomcache import geometry_cache
from .geometry import load_paths
from .margin import scaled_limits
from .runner import environment, pilot_paths, sixdof_paths
from .tables import write_csv
from .transfer import fly
from .verify import COMPARED, OUT, lost

SPEED, ACCELS = 0.95, (0.6, 0.5)
SERIES = {"pointmass": "main", "sixdof": "sixdof"}


def recorded() -> dict:
    """Recorded rows by (series, path, wind, variant, acceleration factor, model)."""
    out = {}
    for model, name in SERIES.items():
        pos = pd.read_csv(C.DATA_DIR / f"positions_{name}.csv.gz")[["key", "path_id", "wind_id", "variant"]]
        t = pos.merge(pd.read_csv(C.DATA_DIR / f"trials_{name}.csv.gz").drop(columns=["path_id", "wind_id"]), on="key")
        out |= {("main", r["path_id"], r["wind_id"], r["variant"], 1.0, model): r for r in t.to_dict("records")}
    t = pd.read_csv(C.DATA_DIR / "trials_margin.csv.gz").query("speed_factor == @SPEED")
    return out | {("S1", r["path_id"], "W10", "V1", r["accel_factor"], r["model"]): r for r in t.to_dict("records")}


def jobs() -> dict[str, list[tuple]]:
    """Flights to repeat, by path: (series, wind, variant, acceleration factor)."""
    paths = load_paths()
    out = {p: [("S1", "W10", "V1", a) for a in ACCELS] for p in sixdof_paths(paths)}
    for p in pilot_paths(paths):
        out[p] += [("main", w, v, 1.0) for w in C.config()["sixdof"]["winds"] for v in (("V1",) if w == "W10" else ("V1", "V2", "V3"))]
    for p, w, v in lost():
        if ("main", w, v, 1.0) not in out[p]:
            out[p].append(("main", w, v, 1.0))
    return out


def flags(m: dict) -> dict:
    """Every decision of a flight that the article uses."""
    get = lambda k: bool(m[k])                                                                       # noqa: E731
    return {"zone": m["clearance_count"] > 0, "overlap": m["collision_count"] > 0, "arrived": get("arrived"), "spatial": get("spatial_violation"),
            **{f"any_{t}": get(f"any_limit_{t}") for t in ("0p1", "1", "5")}, **{f"{n}_{t}": m[f"{n}_time_{t}_s"] > 0 for n in LIMIT_NAMES for t in ("0p1", "1", "5")}}


def one_path(job) -> list[dict]:
    (pid, todo), rows = job, []
    path, winds, old = load_paths()[pid], C.winds(), recorded()
    env, refs, curve = environment(path["city"]), {}, None
    with geometry_cache():
        for series, wid, v, accel in todo:
            true = winds[wid]
            profile, estimate = C.variant_winds(v, true)
            limits = scaled_limits(accel, SPEED) if series == "S1" else C.limits()
            k = (series, profile.id, accel)
            if k not in refs:
                refs[k] = plan_reference(np.asarray(path["control_points_m"]), profile.enu, limits=limits, settings=C.mtsos_settings(), environment=env)
            ref = refs[k]
            curve = curve or Curve(ref.spline, ref.path_length)
            mode = "true" if np.array_equal(estimate.enu, true.enu) else "planned"
            l2 = reference_check(ref, true.enu, C.vehicle())
            for model in SERIES:
                m = {**l2, **flight_check(fly(ref, true.enu, mode, model), ref, env, curve)}
                r = old[(series, pid, wid, v, accel, model)]
                a, b = flags(r), flags(m)
                if series == "main":
                    a, b = ({**x, **{f"l2_{t}": bool(y[f"l2_any_limit_{t}"]) for t in ("0p1", "1", "5")}} for x, y in ((a, r), (b, m)))
                rows.append({"series": series, "path_id": pid, "wind_id": wid, "variant": v, "accel_factor": accel, "model": model, "termination": m["termination"],
                             "same_termination": m["termination"] == r["termination"], "decisions": len(a), "changed": " ".join(n for n in a if a[n] != b[n]),
                             **{f"d_{c}": float(m[c]) - float(r[c]) if pd.notna(m[c]) and pd.notna(r[c]) else np.nan for c in ("time_reference_s", *COMPARED)}})
    return rows


def run(workers: int = 4) -> dict:
    todo = sorted(jobs().items(), key=lambda x: -len(x[1]))
    with mp.get_context("spawn").Pool(workers) as pool:
        t = pd.DataFrame([r for part in pool.imap_unordered(one_path, todo, chunksize=1) for r in part])
    t = t.sort_values(["series", "path_id", "wind_id", "variant", "accel_factor", "model"])
    write_csv(t, OUT / "rerun.csv")
    report = {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "scipy", "casadi", "rotorpy")}, "flights": len(t),
              "decisions": int(t.decisions.sum()), "changed_decisions": int(t.changed.fillna("").str.split().str.len().sum()),
              "changed_terminations": int((~t.same_termination).sum()), "references": len({(r.path_id, r.series, r.accel_factor, r.wind_id if r.variant == "V3" else C.forecast().id) for r in t.itertuples()})}
    for model, g in t.groupby("model"):
        report[model] = {"flights": len(g), "flights_with_changed_decision": int((g.changed.fillna("") != "").sum()),
                         **{c: {"median_abs": float(g[f"d_{c}"].abs().median()), "max_abs": float(g[f"d_{c}"].abs().max())} for c in ("time_reference_s", *COMPARED)}}
    (OUT / "rerun.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report
