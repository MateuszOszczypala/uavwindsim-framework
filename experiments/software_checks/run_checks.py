#!/usr/bin/env python3
"""Numerical checks of the package on its own examples (see README.md of this folder).

All examples use the Warsaw city tile (``examples/warsaw_w_10mps.json`` and
``examples/safety/wind_mismatch_warsaw.json``). The script covers:

* main example (variant A): stage timings, closed-loop metrics, time of the tangential
  acceleration peak, output-writing time;
* the same path in a reversed wind: cases A, B, B' and C, and the
  necessary condition for the eastward displacement;
* numerical verification on the Warsaw geometry: analytic minimum time on a
  straight 500 m segment of a street corridor in wind, accuracy of the time
  parameterisation, the signed distance against brute force over the voxel cubes,
  event detection against a 1 mm re-sampled reference of the same polyline (with all
  samples and with every 200th sample), altitude events of a lowered flight, sample
  spacing, continuous and sampled (zero-order hold) stability of the controller, and
  the integration-step study;
* mesh-step study;
* height sources of the city tiles, runs of the eight city examples, and the status
  of the three deliberately unsafe safety examples in the default (certified) mode.

Needs the package with the city maps and safety checks and the ``examples/`` folder of
the repository::

    python software_checks/run_checks.py                # from experiments/, about 20 min
    python software_checks/run_checks.py --skip-slow    # without the mesh study and city runs

Results are written to ``software_checks/data/``. Wall-clock times depend on the machine.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

#: straight street segment of the Warsaw tile used for the analytic minimum-time test
SEGMENT_X_M = (320.0, 820.0)
SEGMENT_Y_M = 263.5
SEGMENT_Z_M = 10.5
DENSE_STEP_M = 0.001       #: chord length of the re-sampled reference polylines
THIN = 200                 #: keep every THIN-th sample of the reversed-wind flight


def brute_signed_distance(env, points: np.ndarray, window: int = 12) -> np.ndarray:
    """Signed distance by brute force over the voxel cubes within ``window`` voxels.

    Outside the buildings: the distance to the nearest occupied cube. Inside: minus the
    distance to the nearest free cube, the ground below the map being solid. Exact for
    points less than ``window`` voxel sizes from the surface.
    """
    occ = np.asarray(env.occupied, dtype=bool)
    s = np.asarray(env.voxel_size, dtype=float) * np.ones(3)
    lo = np.asarray(env.lower_corner, dtype=float)
    shape = np.asarray(occ.shape)
    offs = np.stack(np.meshgrid(*[np.arange(-window, window + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    out = np.empty(len(points))
    for n, q in enumerate(np.asarray(points, dtype=float)):
        c = np.floor((q - lo) / s).astype(int)
        idx = c + offs
        dom = np.all((idx >= 0) & (idx < shape), axis=1)
        solid = np.zeros(len(idx), dtype=bool)
        solid[dom] = occ[tuple(idx[dom].T)]
        cell_lo = lo + idx * s
        gap = np.maximum(np.maximum(cell_lo - q, q - (cell_lo + s)), 0.0)
        dist = np.sqrt((gap ** 2).sum(axis=1))
        q_inside = bool(np.all((c >= 0) & (c < shape)) and occ[tuple(c)])
        if q_inside:
            out[n] = -dist[~solid & (idx[:, 2] >= 0)].min()
        else:
            out[n] = dist[solid].min()
    return out


def dense_reference(env, limits, t: np.ndarray, p: np.ndarray, step: float = DENSE_STEP_M):
    """The same polyline with every chord that could hold a distance violation split
    into pieces of at most ``step``; returns (axis values, positions, number of chords)."""
    thr = limits.resolve(env)
    d = env.signed_distance(p)
    ell = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cut = max(thr["clearance_m"], thr["vehicle_radius_m"])
    chords = np.flatnonzero((np.minimum(d[:-1], d[1:]) - 0.5 * ell < cut) & (ell > 0))
    ta, pa = [t], [p]
    for k in chords:
        m = int(np.ceil(ell[k] / step))
        f = np.arange(1, m) / m
        ta.append(t[k] + f * (t[k + 1] - t[k]))
        pa.append(p[k] + f[:, None] * (p[k + 1] - p[k]))
    ta, pa = np.concatenate(ta), np.vstack(pa)
    order = np.argsort(ta, kind="stable")
    return ta[order], pa[order], len(chords)


def events(rep):
    return [(e.kind, round(e.start, 4), round(e.end, 4), round(e.depth_m, 4)) for e in rep.events]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=REPO / "src", help="package source folder")
    parser.add_argument("--examples", type=Path, default=REPO / "examples", help="examples folder")
    parser.add_argument("--out", type=Path, default=HERE / "data", help="output folder")
    parser.add_argument("--skip-slow", action="store_true", help="skip the mesh study and the city runs")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.src.resolve()))

    import pandas as pd
    import casadi
    from scipy.integrate import quad
    from scipy.linalg import expm

    import uavwindsim as uws
    from uavwindsim import (MTSOSSettings, Scenario, check_flight, flight_metrics,
                            plan_reference, run_scenario, simulate)
    from uavwindsim.mtsos import load_solver
    from uavwindsim.pipeline import Run, write_outputs
    from uavwindsim.safety import check_path, check_trajectory

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    EX = args.examples
    log_lines: list[str] = []

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log_lines.append(s)

    P("uavwindsim", uws.__version__, "solver digests", uws.verify_vendored_solver())
    P("casadi", casadi.__version__, "numpy", np.__version__, "python", platform.python_version(),
      "machine", platform.processor() or platform.machine())

    # ------------------------------------------------------------------ city tiles
    P("\n[cities] height sources (share of footprint area) and prohibited volume")
    for f in sorted((args.src / "uavwindsim" / "data" / "cities").glob("*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        s = m["statistics"]
        hs = s["height_source_share_by_area"]
        P("  %-10s mapped %.3f floors %.3f imputed %.4f  prohibited %.4f" % (
            m["city"]["key"], hs["height"], hs["num_floors"], hs["imputed"], s["prohibited_fraction"]))

    # ------------------------------------------------------------------ variant A
    scA = Scenario.from_json(EX / "warsaw_w_10mps.json")
    scS = Scenario.from_json(EX / "safety" / "wind_mismatch_warsaw.json")
    assert np.allclose(scA.control_points, scS.control_points)
    t0 = time.perf_counter(); env = scA.load_environment(); t_env = time.perf_counter() - t0
    t0 = time.perf_counter()
    ps = check_path(scA.control_points, env, knots=scA.knots, limits=scA.safety)
    t_path = time.perf_counter() - t0
    t0 = time.perf_counter()
    refA = plan_reference(scA.control_points, scA.wind_enu_mps, knots=scA.knots, limits=scA.limits,
                          settings=scA.mtsos, environment=env, cache_dir=None)
    t_ref = time.perf_counter() - t0
    dg = refA.diagnostics
    t0 = time.perf_counter()
    simA = simulate(refA, scA.vehicle, scA.controller, scA.simulation,
                    true_wind_enu_mps=scA.true_wind_enu_mps, environment=env)
    t_sim = time.perf_counter() - t0
    t0 = time.perf_counter(); safA = check_flight(simA, env, scA.safety); t_saf = time.perf_counter() - t0
    t0 = time.perf_counter()
    mA = flight_metrics(simA, refA, env, scA.limits, safety_report=safA)
    t_met = time.perf_counter() - t0
    P("\n[A] %s: path check %s; status %s, T_ref %.3f s, L %.2f m, %d intervals, steps %d, %s at %.2f s" % (
        scA.name, "clean" if ps.ok else ps.summary_text(), refA.status, refA.duration, refA.path_length,
        dg["mesh_intervals"], len(simA.time_s), simA.termination, simA.arrival_time_s))
    P("[A] timing [s]: environment %.2f, path check %.2f, solver %.2f (preparation %.2f, construction %.2f, "
      "IPOPT %.2f, verification %.2f), flight %.2f, safety %.2f, metrics %.2f" % (
          t_env, t_path, t_ref, dg["preparation_seconds"], dg["construction_seconds"],
          dg["solver_seconds"], dg["verification_seconds"], t_sim, t_saf, t_met))
    for k in ("tracking_error_max_m", "tracking_error_rms_m", "tracking_cross_track_max_m",
              "safety_clearance_min_m", "safety_reference_clearance_min_m",
              "limit_airspeed_max", "limit_airspeed_time_exceeded_s",
              "limit_tangential_accel_max", "limit_tangential_accel_time_exceeded_s",
              "limit_normal_accel_max", "limit_normal_accel_time_exceeded_s",
              "actuator_tilt_max_deg", "actuator_saturation_time_s", "actuator_saturation_fraction"):
        P("   ", k, mA.get(k))
    P("    max climb %.2f m, altitude range %.1f-%.1f m" % (
        float(np.ptp(refA.sample(np.linspace(0, refA.duration, 2001))["position_m"][:, 2])),
        safA.altitude_range_m[0], safA.altitude_range_m[1]))
    der = simA.derived()
    i = int(np.nanargmax(np.abs(der["tangential_accel_mps2"])))
    P("[A] tangential acceleration peak %.3f m/s2 at t = %.2f s" % (
        abs(der["tangential_accel_mps2"][i]), simA.time_s[i]))
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        write_outputs(Run(scA, env, refA, simA, mA, Path(tmp) / "warsaw_A", safety=safA, path_safety=ps))
        P("[A] writing outputs %.2f s" % (time.perf_counter() - t0))

    # ------------------------------------------------------------------ reversed wind
    wW = np.asarray(scA.wind_enu_mps, float)
    wE = np.asarray(scS.true_wind_enu_mps, float)
    va_max = scA.limits.airspeed_max
    dx = scA.control_points[-1][0] - scA.control_points[0][0]
    vg = va_max - np.linalg.norm(wE)
    P("\n[reversed wind] true wind %s m/s; east displacement %.3f m; %.0f m/s x T_ref(A) = %.3f m; "
      "minimum time at %.0f m/s: %.3f s" % (np.round(wE, 3), dx, vg, vg * refA.duration, vg, dx / vg))

    def fly(ref, true_wind, estimate, label):
        ctrl = replace(scA.controller, wind_estimate=estimate)
        sim = simulate(ref, scA.vehicle, ctrl, scA.simulation, true_wind_enu_mps=true_wind, environment=env)
        saf = check_flight(sim, env, scA.safety)
        m = flight_metrics(sim, ref, env, scA.limits, safety_report=saf)
        dt = sim.extras["dt_s"]
        d = env.signed_distance(sim.position_m)
        in_ref = sim.time_s <= ref.duration
        required = np.linalg.norm(sim.ref_velocity_mps[in_ref] - true_wind, axis=1)
        col = saf.of_kind("collision")
        clr = saf.of_kind("clearance")
        return sim, dict(
            variant=label, t_ref=ref.duration, arrival=sim.arrival_time_s,
            tracking_error_max=m["tracking_error_max_m"], tracking_error_rms=m["tracking_error_rms_m"],
            cross_track_max=m["tracking_cross_track_max_m"],
            signed_distance_min=m["safety_min_distance_to_buildings_m"],
            collisions=len(col), collision_s=m["safety_collision_time_s"],
            collision_depth_max=max((e.depth_m for e in col), default=0.0),
            collision_first_start=min((e.start for e in col), default=float("nan")),
            centre_inside_s=float(np.sum(d < 0) * dt),
            clearance_entries=len(clr), clearance_zone_s=m["safety_clearance_violation_time_s"],
            airspeed_required_max=float(required.max()), airspeed_flown_max=m["limit_airspeed_max"],
            airspeed_above_limit_s=m["limit_airspeed_time_exceeded_s"],
            tangential_accel_max=m["limit_tangential_accel_max"],
            tangential_accel_above_limit_s=m["limit_tangential_accel_time_exceeded_s"],
            saturation_s=m["actuator_saturation_time_s"], tilt_max=m["actuator_tilt_max_deg"],
            steps=len(sim.time_s))

    rows = []
    _, r = fly(refA, wW, "planned", "A"); rows.append(r)
    _, r = fly(refA, wE, "true", "B"); rows.append(r)
    simBp, r = fly(refA, wE, scS.controller.wind_estimate, "B'"); rows.append(r)
    t0 = time.perf_counter()
    refC = plan_reference(scA.control_points, wE, knots=scA.knots, limits=scA.limits,
                          settings=scA.mtsos, environment=env, cache_dir=None)
    P("[C] status", refC.status, "T_ref %.3f s, solve %.1f s" % (refC.duration, time.perf_counter() - t0))
    _, r = fly(refC, wE, "planned", "C"); rows.append(r)
    wtab = pd.DataFrame(rows).set_index("variant")
    wtab.to_csv(out / "warsaw_reversed_wind.csv")
    P(wtab.T.to_string())

    # ------------------------------------------------------------------ numerical verification
    lim = scA.limits
    lims = scA.safety
    thr = lims.resolve(env)
    solver = load_solver()
    ix0, ix1 = int(SEGMENT_X_M[0]), int(SEGMENT_X_M[1])
    iy, iz = int(np.floor(SEGMENT_Y_M)), int(np.floor(SEGMENT_Z_M))
    free = not np.asarray(env.prohibited)[ix0:ix1, iy - 1:iy + 2, iz - 1:iz + 2].any()
    L = SEGMENT_X_M[1] - SEGMENT_X_M[0]
    P("\n[verification] straight segment x %.0f-%.0f m, y %.1f m, z %.1f m (L = %.0f m); "
      "voxel rows %d-%d, layers %d-%d outside the prohibited volume: %s" % (
          SEGMENT_X_M[0], SEGMENT_X_M[1], SEGMENT_Y_M, SEGMENT_Z_M, L, iy - 1, iy + 1, iz - 1, iz + 1, free))
    cpS = np.column_stack([np.linspace(*SEGMENT_X_M, 10), np.full(10, SEGMENT_Y_M), np.full(10, SEGMENT_Z_M)])
    srows = []
    for name, w in (("headwind 7 m/s", np.array([-7.0, 0, 0])), ("crosswind 10 m/s", np.array([0, -10.0, 0])),
                    ("tailwind 5 m/s", np.array([5.0, 0, 0]))):
        cap = w[0] + np.sqrt(lim.airspeed_max ** 2 - w @ w + w[0] ** 2)
        t_ana = solver.straight_path_analytic_time(L, cap, lim.tangential_accel, lim.tangential_accel)[0]
        for step in (1.0, 0.25, 0.05):
            t0 = time.perf_counter()
            ref = plan_reference(cpS, w, limits=lim, settings=MTSOSSettings(max_arc_step_m=step, mode="reference"),
                                 environment=env, cache_dir=None)
            solve = time.perf_counter() - t0
            smp = ref.sample(np.linspace(0, ref.duration, 4001))
            va = np.linalg.norm(smp["velocity_mps"] - w, axis=1).max()
            srows.append(dict(case=name, cap=cap, step=step, status=ref.status, t_analytic=t_ana,
                              t_solver=ref.duration, error=ref.duration - t_ana, peak_airspeed=va, solve_s=solve))
            P("  %-17s cap %.4f step %.2f  %s analytic %.6f s  solver %.6f s  error %.2e s  peak airspeed %.6f" % (
                name, cap, step, ref.status, t_ana, ref.duration, ref.duration - t_ana, va))
    pd.DataFrame(srows).to_csv(out / "straight_segment.csv", index=False)

    rng = np.random.default_rng(1)
    smp = refA.sample(np.sort(rng.uniform(0, refA.duration, 400)))
    d1 = refA.spline.derivative(1)
    knots = np.unique(refA.knots)
    errs = []
    for u, s in zip(smp["u"], smp["arc_length_m"]):
        edges = np.r_[0.0, knots[(knots > 0) & (knots < u)], u]
        S = sum(quad(lambda x: np.linalg.norm(d1(x)), a, b, epsabs=1e-12, epsrel=1e-12, limit=200)[0]
                for a, b in zip(edges[:-1], edges[1:]))
        errs.append(abs(S - s))
    P("  time parameterisation of the Warsaw path, 400 random times: max arc-length error %.2e m" % max(errs))

    rng = np.random.default_rng(2)
    lo, hi = np.asarray(env.lower_corner, float), np.asarray(env.upper_corner, float)
    cand = rng.uniform(lo, hi, size=(400_000, 3))
    dc = env.signed_distance(cand)
    pts_out = cand[(dc > 0) & (dc <= 10.0)][:1000]
    pts_in = cand[(dc < 0) & (dc >= -10.0)][:300]
    for label, pts in (("outside", pts_out), ("inside", pts_in)):
        d_pkg = env.signed_distance(pts)
        d_bf = brute_signed_distance(env, pts)
        P("  signed distance, %d random points %s buildings (d %.2f to %.2f m): max |package - brute force| %.2e m" % (
            len(pts), label, d_pkg.min(), d_pkg.max(), np.abs(d_pkg - d_bf).max()))

    for label, (t, p) in (("reversed-wind flight B', all samples", (simBp.time_s, simBp.position_m)),
                          ("reversed-wind flight B', every %dth sample" % THIN,
                           (simBp.time_s[::THIN], simBp.position_m[::THIN]))):
        ell = np.linalg.norm(np.diff(p, axis=0), axis=1).max()
        Td, Pd, nch = dense_reference(env, lims, t, p)
        P("  %s: largest chord %.4f m, detection guaranteed deeper than l/18 + tol = %.4f m" % (
            label, ell, ell / 18 + thr["tolerance_m"]))
        P("     1 mm reference (%d chords re-sampled, %d points):" % (nch, len(Td)),
          events(check_trajectory(Td, Pd, env, limits=replace(lims, resample=0))))
        P("     without re-sampling:", events(check_trajectory(t, p, env, limits=replace(lims, resample=0))))
        P("     with re-sampling (%d):" % lims.resample, events(check_trajectory(t, p, env, limits=lims)))

    low = simA.position_m - np.array([0.0, 0.0, 4.0])
    z, t = low[:, 2], simA.time_s
    zc = thr["altitude_min_m"] - thr["tolerance_m"]
    k = np.flatnonzero(np.diff(np.sign(z - zc)) != 0)
    cross = [t[i] + (zc - z[i]) / (z[i + 1] - z[i]) * (t[i + 1] - t[i]) for i in k]
    P("  flight A lowered by 4 m: z crosses %.2f m at %s s, min z %.4f m (expected depth %.4f m)" % (
        zc, np.round(cross, 4).tolist(), z.min(), thr["altitude_min_m"] - z.min()))
    P("     events:", [e for e in events(check_trajectory(t, low, env, limits=lims)) if e[0].startswith("altitude")])
    ellA = np.linalg.norm(np.diff(simA.position_m, axis=0), axis=1).max()
    P("  flight A: largest sample spacing %.4f m, guarantee %.4f m" % (ellA, ellA / 18 + thr["tolerance_m"]))

    tau = scA.vehicle.thrust_time_constant_s
    c = scA.controller
    for axis, wn in (("horizontal", c.horizontal_frequency_radps), ("vertical", c.vertical_frequency_radps)):
        kp, kd, ki = wn ** 2, 2 * c.damping_ratio * wn, c.integral_gain
        cont = np.roots([tau, 1, kd, kp, ki]).real.max()
        for hz in (100.0, 50.0, 20.0, 10.0):
            h = 1 / hz
            A = np.array([[0, 1, 0], [0, 0, 1], [0, 0, -1 / tau]])
            B = np.array([[0], [0], [1 / tau]])
            M = expm(np.block([[A, B], [np.zeros((1, 4))]]) * h)
            Ad, Bd = M[:3, :3], M[:3, 3:]
            Acl = np.block([[Ad - Bd @ np.array([[kp, kd, 0.0]]), -Bd * ki], [np.array([[h, 0, 0]]), np.ones((1, 1))]])
            P("  %-10s continuous max Re %.4f; zero-order hold %5.1f Hz spectral radius %.6f" % (
                axis, cont, hz, max(abs(np.linalg.eigvals(Acl)))))

    rows = []
    for dt in (0.01, 0.005, 0.0025, 0.001):
        s_ = simulate(refA, scA.vehicle, scA.controller, replace(scA.simulation, dt_s=dt),
                      true_wind_enu_mps=wW, environment=env)
        m_ = flight_metrics(s_, refA, env, scA.limits)
        rows.append(dict(dt=dt, err_max=m_["tracking_error_max_m"], clear_min=m_["safety_clearance_min_m"],
                         va_max=m_["limit_airspeed_max"], at_max=m_["limit_tangential_accel_max"]))
    dtab = pd.DataFrame(rows)
    dtab.to_csv(out / "integration_step_study.csv", index=False)
    P("  integration step\n" + dtab.to_string())
    P("  step 0.01 s against 0.001 s: |differences| " + ", ".join(
        "%s %.2e" % (k, abs(dtab[k].iloc[0] - dtab[k].iloc[-1])) for k in ("err_max", "clear_min", "va_max", "at_max")))

    if args.skip_slow:
        (out / "log.txt").write_text("\n".join(log_lines), encoding="utf-8")
        return 0

    # ------------------------------------------------------------------ mesh study
    rows = []
    for step in (1.0, 0.5, 0.25, 0.1, 0.05):
        t0 = time.perf_counter()
        r_ = plan_reference(scA.control_points, wW, knots=scA.knots, limits=scA.limits,
                            settings=replace(scA.mtsos, max_arc_step_m=step), environment=env, cache_dir=None)
        solve = time.perf_counter() - t0
        s_ = simulate(r_, scA.vehicle, scA.controller, scA.simulation, true_wind_enu_mps=wW, environment=env)
        m_ = flight_metrics(s_, r_, env, scA.limits)
        rows.append(dict(step=step, intervals=r_.diagnostics["mesh_intervals"], t_ref=r_.duration, solve_s=solve,
                         status=r_.status, err_max=m_["tracking_error_max_m"], va_max=m_["limit_airspeed_max"],
                         at_max=m_["limit_tangential_accel_max"]))
        P("  mesh %.2f m: %s" % (step, rows[-1]))
    mtab = pd.DataFrame(rows)
    mtab.to_csv(out / "mesh_study.csv", index=False)
    P("\n[mesh study]\n" + mtab.to_string())

    # ------------------------------------------------------------------ city and safety examples
    rows = []
    for city in ("warsaw", "london", "vienna", "new_york", "chicago", "sao_paulo", "singapore", "osaka"):
        run = run_scenario(Scenario.from_json(EX / "cities" / f"{city}.json"), None)
        m = run.metrics
        rows.append(dict(city=city, status=run.reference.status, termination=m["termination"],
                         t_ref=run.reference.duration, length=run.reference.path_length,
                         err_max=m["tracking_error_max_m"], clear_min=m["safety_clearance_min_m"],
                         zone_s=m["safety_time_in_clearance_zone_s"], va_ratio=m["limit_airspeed_ratio"]))
    ctab = pd.DataFrame(rows)
    ctab.to_csv(out / "city_examples.csv", index=False)
    P("\n[city examples]\n" + ctab.to_string())

    for name in ("collision_warsaw_direct", "clearance_vienna_no_zone", "altitude_sao_paulo"):
        d = json.loads((EX / "safety" / f"{name}.json").read_text(encoding="utf-8"))
        d["mtsos"].update(mode="reference", max_arc_step_m=0.25)
        try:
            run = run_scenario(Scenario.from_dict(d), None)
            P("[safety example] %s in the default mode: %s" % (name, run.reference.status))
        except Exception as exc:  # the expected outcome: the path is rejected
            P("[safety example] %s in the default mode: %s: %s" % (name, type(exc).__name__, exc))

    (out / "log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
