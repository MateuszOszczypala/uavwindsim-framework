"""Numerical verification (protocol, Section 8). One factor is changed at a time.

``python -m closedloop verify <check>`` writes ``data/verification/<check>.csv``:

``line``      minimum time on a straight segment against the closed-form solution
``identity``  V1 = V2 = V3 in the forecast wind, run separately; V1 and V2 references; V2 and V3 curves
``l2``        maximum airspeed of L2 with samples 2 ms and 0.1 ms apart
``mesh``      solver mesh 0.5 m against 0.05 m, with all decisions
``step``      integration step 0.01 s against 0.001 s, controller fixed at 100 Hz, with all decisions
``detector``  event detector on one polyline against a 1 cm re-sampling of the same polyline, and the
              change of the polyline itself when 9 of 10 samples are dropped
``inner``     6-DoF inner step 5 ms against 1 ms with tight integrator tolerances
``loop``      acceleration overshoot of the linear closed loop of L3 after a step of the reference acceleration
``attitude``  6-DoF attitude loop with damping ratio 0.7 at the same delay, and with half the inertia (S3)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from uavwindsim import plan_reference, simulate
from uavwindsim.safety import check_trajectory

from . import config as C
from .evaluate import Curve, flight_check, limit_metrics, reference_check, tolerance_tag
from .geomcache import geometry_cache
from .geometry import load_paths
from .runner import environment, get_reference, pilot_paths
from .tables import write_csv

OUT = C.DATA_DIR / "verification"
COMPARED = ("tracking_error_max_m", "tracking_error_rms_m", "path_distance_max_m", "signed_distance_min_m",
            "time_arrival_s", "airspeed_max", "tangential_accel_max", "normal_accel_max", "total_accel_max",
            "climb_speed_max", "descent_speed_max", "saturation_time_s")


def _no_log(row) -> None:
    return None


def decision_fields() -> list[str]:
    return ["zone", "spatial_violation", "overlap", "arrived"] + \
        [f"any_limit_{tolerance_tag(t)}" for t in C.config()["evaluation"]["limit_tolerances"]]


def _decide(m: dict) -> dict:
    return {**m, "zone": m["clearance_count"] > 0, "overlap": m["collision_count"] > 0}


def _reference(pid, wid, step=None):
    path = load_paths()[pid]
    env = environment(path["city"])
    ref, _ = get_reference(path, env, C.winds()[wid], _no_log, step)
    return path, env, ref


def _fly(ref, env, curve, estimate, true, dt=None, model="pointmass", **kw):
    c = C.controller("true" if estimate == "true" else "planned")
    if model == "sixdof":
        from .sixdof import simulate_sixdof
        sim = simulate_sixdof(ref, C.vehicle(), c, C.simulation(), true, **kw)
    else:
        sim = simulate(ref, C.vehicle(), c, C.simulation(dt), true_wind_enu_mps=true)
    return sim, _decide(flight_check(sim, ref, env, curve))


def trials(winds=None):
    """(path, wind, variant, wind of the profile, estimate) of the pilot, without repeated inputs."""
    for pid in pilot_paths(load_paths()):
        for wid in winds or C.config()["sixdof"]["winds"]:
            for v in ("V1", "V2", "V3"):
                if wid == "W10" and v != "V1":
                    continue
                yield pid, wid, v, ("W10" if v != "V3" else wid), ("planned" if v == "V1" else "true")


# ------------------------------------------------------------------------------- checks
def line(_=None) -> list[dict]:
    """500 m eastward segment: T = L / V + V / a with V = w_x + sqrt(Va^2 - w_y^2)."""
    lim, rows = C.limits(), []
    cp = np.c_[np.linspace(0, 500, 10), np.zeros(10), np.full(10, 20.0)]
    for w in ((0, 0), (10, 0), (-10, 0), (0, 10), (10, 10)):
        v = w[0] + np.sqrt(lim.airspeed_max ** 2 - w[1] ** 2)
        exact = 500 / v + v / lim.tangential_accel
        for step in (1.0, 0.5):
            ref = plan_reference(cp, np.array([*w, 0.0]), limits=lim, settings=C.mtsos_settings(step, "kinematic_only"))
            rows.append({"wind_x_mps": w[0], "wind_y_mps": w[1], "mesh_step_m": step, "exact_s": exact,
                         "solver_s": ref.duration, "relative_error": ref.duration / exact - 1})
    return rows


def identity(pid: str) -> list[dict]:
    path, env, nominal = _reference(pid, "W10")
    wind = C.winds()["W10"].enu
    curve = Curve(nominal.spline, nominal.path_length)
    runs = {}
    for v in ("V1", "V2", "V3"):
        # Each variant is computed from scratch, V3 with its own solver call.
        ref = nominal if v != "V3" else plan_reference(np.asarray(path["control_points_m"]), wind, limits=C.limits(),
                                                       settings=C.mtsos_settings(), environment=env)
        runs[v] = (ref, *_fly(ref, env, curve, "planned" if v == "V1" else "true", wind))
    same = {f"flight_{a}_{b}": all(np.array_equal(getattr(runs[a][1], f), getattr(runs[b][1], f))
                                   for f in ("position_m", "velocity_mps", "acceleration_mps2", "thrust_mps2"))
            for a, b in (("V1", "V2"), ("V2", "V3"))}
    _, _, other = _reference(pid, "D180")
    return [{"path_id": pid, **same, "metrics_equal": runs["V1"][2] == runs["V3"][2],
             "curve_V2_V3_equal": bool(np.array_equal(other.control_points, nominal.control_points)
                                       and np.array_equal(other.knots, nominal.knots)),
             "time_V2_s": nominal.duration, "time_V3_D180_s": other.duration}]


def l2(pid: str) -> list[dict]:
    rows = []
    for wid in C.winds():
        for pw in {"W10", wid} & set(C.config()["sixdof"]["winds"]):
            _, _, ref = _reference(pid, pw)
            if ref is None:
                continue
            w = C.winds()[wid].enu
            coarse = reference_check(ref, w, C.vehicle())["l2_airspeed_max"]
            t = np.union1d(np.arange(0, ref.duration, 1e-4), ref.t_nodes)
            fine = max(float(np.linalg.norm(ref.sample(part)["velocity_mps"] - w, axis=1).max())
                       for part in np.array_split(t, max(1, len(t) // 200000)))
            rows.append({"path_id": pid, "wind_id": wid, "profile_wind": pw, "airspeed_2ms": coarse,
                         "airspeed_0p1ms": fine, "difference": fine - coarse,
                         "bound": C.limits().total_accel * C.config()["evaluation"]["reference_dt_s"] / 2})
    return rows


def _compare(key, base, other) -> dict:
    row = dict(key)
    for n in COMPARED:
        a, b = base[n], other[n]
        row[n] = a
        row[f"d_{n}"] = None if a is None or b is None else b - a
    for n in decision_fields():
        row[n], row[f"changed_{n}"] = bool(base[n]), bool(base[n]) != bool(other[n])
    return row


def mesh(pid: str) -> list[dict]:
    """Fine references in the forecast wind and in the reversed wind; V1 and V2 in all four winds."""
    fine_step, rows = 0.05, []
    path, env, _ = _reference(pid, "W10")
    with geometry_cache():
        fine = {}
        for wid in ("W10", "D180"):
            t0 = time.perf_counter()
            fine[wid] = _reference(pid, wid, fine_step)[2]
            print(pid, wid, f"{time.perf_counter() - t0:.0f} s", flush=True)
    for p, wid, v, pw, est in trials():
        if p != pid or pw not in fine or fine[pw] is None:
            continue
        _, _, ref = _reference(pid, pw)
        w = C.winds()[wid].enu
        curve = Curve(ref.spline, ref.path_length)
        a = {**_fly(ref, env, curve, est, w)[1], **reference_check(ref, w, C.vehicle())}
        b = {**_fly(fine[pw], env, curve, est, w)[1], **reference_check(fine[pw], w, C.vehicle())}
        row = _compare({"path_id": pid, "wind_id": wid, "variant": v}, a, b)
        row.update(time_reference_s=a["time_reference_s"], d_time_reference_s=b["time_reference_s"] - a["time_reference_s"],
                   l2_airspeed_max=a["l2_airspeed_max"], d_l2_airspeed_max=b["l2_airspeed_max"] - a["l2_airspeed_max"],
                   changed_l2=a["l2_any_limit_0p1"] != b["l2_any_limit_0p1"])
        rows.append(row)
    return rows


def step(pid: str) -> list[dict]:
    rows = []
    for p, wid, v, pw, est in trials():
        if p != pid:
            continue
        _, env, ref = _reference(pid, pw)
        w = C.winds()[wid].enu
        curve = Curve(ref.spline, ref.path_length)
        s1, m1 = _fly(ref, env, curve, est, w)
        s2, m2 = _fly(ref, env, curve, est, w, dt=0.001)
        row = _compare({"path_id": pid, "wind_id": wid, "variant": v}, m1, m2)
        n = min(len(s1), (len(s2) - 1) // 10 + 1)
        row["position_difference_max_m"] = float(np.linalg.norm(s1.position_m[:n] - s2.position_m[:10 * n:10][:n], axis=1).max())
        rows.append(row)
    return rows


def _depths(t, p, env) -> dict:
    r = check_trajectory(t, p, env, limits=C.safety_limits())
    return {k: max((e.depth_m for e in r.of_kind(k)), default=0.0) for k in ("collision", "clearance")} | \
        {f"{k}_count": len(r.of_kind(k)) for k in ("collision", "clearance")}


def _dense(t, p, spacing=0.01):
    gap = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(np.maximum(gap, 1e-12))]
    q = np.union1d(s, np.arange(0.0, s[-1], spacing))
    return np.interp(q, s, t), np.c_[[np.interp(q, s, p[:, i]) for i in range(3)]].T


def detector(pid: str) -> list[dict]:
    rows = []
    for p, wid, v, pw, est in trials(["D+030", "D180"]):
        if p != pid:
            continue
        _, env, ref = _reference(pid, pw)
        sim, _ = _fly(ref, env, Curve(ref.spline, ref.path_length), est, C.winds()[wid].enu)
        t, x = sim.time_s, sim.position_m
        full, thin = (t, x), (np.r_[t[::10], t[-1]], np.r_[x[::10], x[-1:]])
        found = {}
        for name, (tt, xx) in (("full", full), ("thin", thin)):
            found[name] = (_depths(tt, xx, env), _depths(*_dense(tt, xx), env), float(np.linalg.norm(np.diff(xx, axis=0), axis=1).max()))
        for kind in ("collision", "clearance"):
            f, h = found["full"], found["thin"]
            rows.append({"path_id": pid, "wind_id": wid, "variant": v, "kind": kind,
                         "chord_full_m": f[2], "chord_thin_m": h[2], "depth_m": f[1][kind],
                         "detector_error_full_m": f[1][kind] - f[0][kind], "detector_error_thin_m": h[1][kind] - h[0][kind],
                         "polyline_change_m": h[1][kind] - f[1][kind], "missed_full": bool(f[1][kind] > 0 and f[0][kind] == 0),
                         "missed_thin": bool(h[1][kind] > 0 and h[0][kind] == 0)})
    return rows


def inner(pid: str) -> list[dict]:
    rows = []
    for p, wid, v, pw, est in trials(["W10", "D180"]):
        if p != pid or v == "V2":
            continue
        _, env, ref = _reference(pid, pw)
        w = C.winds()[wid].enu
        curve = Curve(ref.spline, ref.path_length)
        a, ma = _fly(ref, env, curve, est, w, model="sixdof")
        b, mb = _fly(ref, env, curve, est, w, model="sixdof", step=0.001, integrator={"method": "RK45", "rtol": 1e-8, "atol": 1e-10})
        row = _compare({"path_id": pid, "wind_id": wid, "variant": v}, ma, mb)
        n = min(len(a), len(b))
        row["position_difference_max_m"] = float(np.linalg.norm(a.position_m[:n] - b.position_m[:n], axis=1).max())
        rows.append(row)
    return rows


def integrator(pid: str) -> list[dict]:
    """RotorPy updates the rotor commands once per inner step, so the check ``inner`` changes the rate of the attitude
    loop as well. Here the step stays at 5 ms and only the tolerances of the integrator are tightened."""
    _, env, ref = _reference(pid, "W10")
    w, curve = C.winds()["D180"].enu, Curve(ref.spline, ref.path_length)
    a, ma = _fly(ref, env, curve, "planned", w, model="sixdof")
    b, mb = _fly(ref, env, curve, "planned", w, model="sixdof", integrator={"method": "RK45", "rtol": 1e-8, "atol": 1e-10})
    n = min(len(a), len(b))
    return [{**_compare({"path_id": pid, "wind_id": "D180", "variant": "V1"}, ma, mb),
             "position_difference_max_m": float(np.linalg.norm(a.position_m[:n] - b.position_m[:n], axis=1).max())}]


def attitude(pid: str) -> list[dict]:
    """Only this process changes its copy of the configuration."""
    base, rows = dict(C.config()["sixdof"]), []
    cases = {"study": {}, "damping_0.7": {"attitude_damping_ratio": 0.7},
             "half_inertia": {"inertia_kgm2": [0.5 * x for x in base["inertia_kgm2"]]}}
    for wid in base["winds"]:
        _, env, ref = _reference(pid, "W10")
        curve, w = Curve(ref.spline, ref.path_length), C.winds()[wid].enu
        rows.append({"path_id": pid, "wind_id": wid, "case": "L3", **_fly(ref, env, curve, "planned", w)[1]})
        for name, change in cases.items():
            C.config()["sixdof"] = {**base, **change}
            sim, m = _fly(ref, env, curve, "planned", w, model="sixdof")
            rows.append({"path_id": pid, "wind_id": wid, "case": name, **m,
                         "rotor_saturation_s": sim.extras["rotor_saturation_s"]})
        C.config()["sixdof"] = base
    return rows


def saturation(pid: str) -> list[dict]:
    """Exploratory, added after the pilot: do the vertical accelerations of L4 above the limits coincide with rotor
    commands outside the speed range? Flights in the forecast wind; "near" means within 0.2 s."""
    from . import sixdof
    _, env, ref = _reference(pid, "W10")
    log, make = [], sixdof.make_vehicle

    def logged(*a, **k):
        quad = make(*a, **k)
        command = quad.get_cmd_motor_speeds

        def f(state, control):
            v = command(state, control)
            total = lambda x: quad.k_eta * float(np.sum(np.sign(x) * x ** 2)) / quad.mass          # noqa: E731
            log.append((bool((v > quad.rotor_speed_max * (1 + 1e-9)).any() or (v < quad.rotor_speed_min * (1 - 1e-9)).any()),
                        total(np.clip(v, quad.rotor_speed_min, quad.rotor_speed_max)) - total(v)))
            return v
        quad.get_cmd_motor_speeds = f
        return quad
    sixdof.make_vehicle = logged
    try:
        sim = sixdof.simulate_sixdof(ref, C.vehicle(), C.controller("planned"), C.simulation(), C.forecast().enu)
    finally:
        sixdof.make_vehicle = make
    per = round(len(log) / len(sim))                    # evaluations per control period, the first one at the logged state
    sat, change = np.array(log[::per], dtype=float).T
    sat = sat.astype(bool)
    near = np.convolve(sat, np.ones(41), "same") > 0
    a, lim, dt = sim.acceleration_mps2[:, 2], C.limits(), C.simulation().dt_s
    over = (a > 1.001 * lim.upward_accel) | (-a > 1.001 * lim.downward_accel)
    return [{"path_id": pid, "saturated_s": sat.sum() * dt, "share_of_time_near_saturation": near.mean(), "vertical_over_s": over.sum() * dt,
             "vertical_over_near_s": (over & near).sum() * dt, "thrust_change_min_mps2": change.min(), "thrust_change_max_mps2": change.max()}]


def loop(_=None) -> list[dict]:
    """Exploratory, added after the pilot. Without saturation and with exact drag compensation the flown
    acceleration follows the reference acceleration through (s^3 + kd s^2 + kp s + ki) / (tau s^4 + s^3 +
    kd s^2 + kp s + ki). After a step the peak is 1 + o times the step, so a profile that starts at the limit
    reaches 1 + o times the limit and one that switches from -A to +A reaches 1 + 2 o."""
    from scipy import signal
    c, tau, rows = C.controller("true"), C.vehicle().thrust_time_constant_s, []
    for axis, kp, kd in (("horizontal", c.kp[0], c.kd[0]), ("vertical", c.kp[2], c.kd[2])):
        den = [tau, 1.0, kd, kp, c.integral_gain]
        t, y = signal.step(signal.TransferFunction(den[1:], den), T=np.linspace(0, 10, 20001))
        o = float(y.max() - 1)
        rows.append({"axis": axis, "overshoot": o, "time_of_peak_s": float(t[y.argmax()]), "start_ratio": 1 + o,
                     "switch_ratio": 1 + 2 * o, "sufficient_factor": 1 / (1 + 2 * o),
                     "poles_real_max": float(np.roots(den).real.max())})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "loop.json").write_text(json.dumps({f"{k}_{r['axis']}": v for r in rows for k, v in r.items() if k != "axis"},
                                              indent=1), encoding="utf-8")
    write_csv(pd.DataFrame(attitude_loop()), OUT / "attitude_loop.csv")
    return rows


def attitude_loop() -> list[dict]:
    """Poles and step response of the linear attitude loop of L4, kp / (tau_m s^3 + s^2 + kd s + kp), for the nominal
    damping ratios of the study and of S3. The nominal ratio refers to the loop without the motor lag."""
    from scipy import signal
    c, rows = C.config()["sixdof"], []
    for ratio in (c["attitude_damping_ratio"], 0.7):
        kp = (2 * ratio / c["attitude_delay_s"]) ** 2
        kd, tau = c["attitude_delay_s"] * kp, c["motor_time_constant_s"]
        poles = np.roots([tau, 1.0, kd, kp])
        pair, real = poles[poles.imag > 1e-9][0], poles[np.abs(poles.imag) <= 1e-9][0]
        t, y = signal.step(signal.TransferFunction([kp], [tau, 1.0, kd, kp]), T=np.linspace(0, 5, 50001))
        rows.append({"nominal_damping": ratio, "kp_per_s2": kp, "kd_per_s": kd, "pole_real_per_s": real.real, "pair_real_per_s": pair.real,
                     "pair_imag_per_s": pair.imag, "pair_damping": -pair.real / abs(pair), "pair_frequency_radps": abs(pair),
                     "rise_10_90_s": t[np.argmax(y >= 0.9)] - t[np.argmax(y >= 0.1)], "overshoot": y.max() - 1, "time_of_peak_s": t[y.argmax()],
                     "settling_2pct_s": t[np.flatnonzero(np.abs(y - 1) > 0.02)[-1] + 1], "delay_s": float(np.trapezoid(1 - y, t))})
    return rows


def lost() -> list[tuple[str, str, str]]:
    """L4 flights of the series ``sixdof`` that did not arrive, one entry per position."""
    pos = pd.read_csv(C.DATA_DIR / "positions_sixdof.csv.gz")
    end = pd.read_csv(C.DATA_DIR / "trials_sixdof.csv.gz", usecols=["key", "termination"])
    d = pos.merge(end, on="key").query("termination != 'arrived'")
    return list(d[["path_id", "wind_id", "variant"]].itertuples(index=False, name=None))


def impact(job) -> list[dict]:
    """Exploratory, added after the L4 series: flights that did not arrive, repeated with rotor commands updated
    every 1 ms instead of 5 ms (with tight tolerances of the integrator) and with the attitude dynamics of the check ``attitude``. ``tilt`` is the angle between the body axis and
    the vertical, ``roll_over_s`` the time at which it passes 90 degrees."""
    (pid, wid, v), rows = job, []
    base = dict(C.config()["sixdof"])
    _, env, ref = _reference(pid, wid if v == "V3" else "W10")
    curve, w = Curve(ref.spline, ref.path_length), C.winds()[wid].enu
    fine = {"step": 0.001, "integrator": {"method": "RK45", "rtol": 1e-8, "atol": 1e-10}}
    cases = {"study": ({}, {}), "fast_update": ({}, fine), "damping_0.7": ({"attitude_damping_ratio": 0.7}, {}),
             "half_inertia": ({"inertia_kgm2": [0.5 * x for x in base["inertia_kgm2"]]}, {})}
    point = None
    for model, name, change, kw in [("pointmass", "L3", {}, {})] + [("sixdof", k, *c) for k, c in cases.items()]:
        C.config()["sixdof"] = {**base, **change}
        sim, m = _fly(ref, env, curve, "planned" if v == "V1" else "true", w, model=model, **kw)
        point = point or sim                                            # the L3 flight, compared up to the end of each other flight
        n = min(len(point), len(sim))
        f = sim.thrust_mps2 / np.linalg.norm(sim.thrust_mps2, axis=1, keepdims=True)
        cmd = sim.thrust_cmd_mps2 / np.linalg.norm(sim.thrust_cmd_mps2, axis=1, keepdims=True)
        over = np.flatnonzero(f[:, 2] < 0)
        rows.append({"path_id": pid, "wind_id": wid, "variant": v, "case": name, "end_s": sim.time_s[-1],
                     "tilt_max_deg": np.degrees(np.arccos(f[:, 2].min())), "tilt_command_max_deg": np.degrees(np.arccos(cmd[:, 2].min())),
                     "roll_over_s": sim.time_s[over[0]] if len(over) else np.nan,
                     "reference_altitude_m": sim.ref_position_m[over[0] if len(over) else 0, 2],
                     **{k: m[k] for k in ("termination", "tracking_error_max_m", "path_distance_max_m", "signed_distance_min_m", "spatial_violation")},
                     "common_end_s": sim.time_s[n - 1], **{f"{k}_common_error_max_m": float(np.linalg.norm((x.position_m - x.ref_position_m)[:n], axis=1).max())
                                                           for k, x in (("l3", point), ("flight", sim))}})
    C.config()["sixdof"] = base
    return rows


CHECKS = {f.__name__: f for f in (line, loop, identity, l2, mesh, step, detector, inner, integrator, attitude, saturation, impact)}


def run(name: str, workers: int = 4) -> pd.DataFrame:
    """Run one check on the pilot paths and write its table."""
    f = CHECKS[name]
    if name in ("line", "loop"):
        rows = f()
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            rows = [r for part in pool.imap(f, lost() if name == "impact" else pilot_paths(load_paths()), chunksize=1) for r in part]
    table = pd.DataFrame(rows)
    write_csv(table, OUT / f"{name}.csv")
    return table


def summary() -> pd.DataFrame:
    """Largest absolute change of every outcome and number of changed decisions, per check."""
    rows = []
    for name in ("mesh", "step", "inner", "integrator"):
        file = OUT / f"{name}.csv"
        if not file.exists():
            continue
        t = pd.read_csv(file)
        for col in [c for c in t if c.startswith("d_") or c == "position_difference_max_m"]:
            x = pd.to_numeric(t[col], errors="coerce").abs()
            rows.append({"check": name, "quantity": col.removeprefix("d_"), "flights": len(t), "median_abs": x.median(), "max_abs": x.max()})
        for col in [c for c in t if c.startswith("changed_")]:
            rows.append({"check": name, "quantity": col, "flights": len(t), "changed": int(t[col].astype(bool).sum())})
    out = pd.DataFrame(rows)
    write_csv(out, OUT / "summary.csv")
    return out
