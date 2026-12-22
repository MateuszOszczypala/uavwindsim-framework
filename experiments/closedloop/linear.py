"""Exploratory analysis (added after the pilot): can the limit violations of L3 be predicted without a flight?

Without saturation, and with the drag evaluated along the reference instead of along the flight, the tracking
error of the L3 loop obeys a linear equation with constant coefficients. With the position error e, its integral q
and the thrust acceleration y without gravity,

    e'' = a_ref - y - d(v_ref - w_true),    tau y' = a_ref + kp e + kd e' + ki q - d(v_ref - w_controller) - y.

The equation is solved by a recursive filter in one pass over the time grid of the flight, and the predicted
motion is judged by the same function as the flights. Every position of the main series is predicted.
Writes ``data/linear.csv.gz``.
"""
from __future__ import annotations

import multiprocessing as mp
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import signal

from . import config as C
from .evaluate import limit_metrics
from .geometry import load_paths
from .runner import VARIANTS, environment, get_reference
from .tables import write_csv


@lru_cache(maxsize=4)
def filters(dt: float) -> list[tuple]:
    """Per axis: denominator and numerators[input][output] of the discrete loop. Inputs: right-hand sides of the
    equations of e'' and y; outputs: e, e' and y."""
    c, tau, out = C.controller("true"), C.vehicle().thrust_time_constant_s, []
    for kp, kd in zip(c.kp, c.kd):
        a = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1.0], [c.integral_gain / tau, kp / tau, kd / tau, -1 / tau]])
        b = np.array([[0, 0], [0, 0], [1, 0], [0, 1 / tau]])
        ad, bd, *_ = signal.cont2discrete((a, b, np.eye(4), np.zeros((4, 2))), dt)
        den, nums = None, []
        for j in range(2):
            num, den = signal.ss2tf(ad, bd, np.eye(4)[1:], np.zeros((3, 2)), input=j)
            nums.append(num)
        out.append((den, nums))
    return out


def predict(ref, wind_true, wind_controller, dt: float) -> dict[str, np.ndarray]:
    """Velocity, acceleration and position error of the linear loop until the end of the reference."""
    t = np.arange(0.0, ref.duration, dt)
    s, drag = ref.sample(t), C.vehicle().drag_acceleration
    v_ref, a_ref = s["velocity_mps"], s["acceleration_mps2"]
    d_true, start = drag(v_ref - wind_true), drag(-np.asarray(wind_true, dtype=float))   # start: hover in the true wind
    right = (a_ref - d_true + start, a_ref - drag(v_ref - wind_controller) + start)
    e, de, y = (np.zeros_like(a_ref) for _ in range(3))
    for k, (den, nums) in enumerate(filters(dt)):
        for num, r in zip(nums, right):
            for target, b in zip((e, de, y), num):
                target[:, k] += signal.lfilter(b, den, r[:, k])
    return {"time_s": t, "velocity_mps": v_ref - de, "acceleration_mps2": y - start + d_true, "error_m": e}


def one_path(pid: str) -> list[dict]:
    path, rows, dt = load_paths()[pid], [], C.simulation().dt_s
    env, forecast = environment(path["city"]), C.forecast()
    for wid, wind in C.winds().items():
        for variant in VARIANTS[:1] if wid == forecast.id else VARIANTS:
            ref, key = get_reference(path, env, wind if variant == "V3" else forecast, lambda row: None)
            if ref is None:
                continue
            t0 = time.perf_counter()
            p = predict(ref, wind.enu, forecast.enu if variant == "V1" else wind.enu, dt)
            m = limit_metrics(p["velocity_mps"], p["acceleration_mps2"], wind.enu, dt)
            rows.append({"path_id": pid, "wind_id": wid, "variant": variant, "ref_key": key, "seconds": time.perf_counter() - t0,
                         "tracking_error_max_m": float(np.linalg.norm(p["error_m"], axis=1).max()), **m})
    return rows


def run(workers: int = 4) -> pd.DataFrame:
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = [r for part in pool.imap(one_path, list(load_paths()), chunksize=4) for r in part]
    table = pd.DataFrame(rows)
    write_csv(table, C.DATA_DIR / "linear.csv.gz")
    return table
