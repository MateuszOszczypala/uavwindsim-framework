"""Statistics of the experiment on small constructed tables with known answers."""
import numpy as np
import pandas as pd
import pytest

from closedloop import analysis as A
from closedloop import config as C


def _frame(rng, per_pair=6):
    rows = [(c, f"{c}-p{k}", rng.random() < 0.3 + 0.1 * k, rng.random() < 0.8)
            for c in C.config()["cities"] for k in range(1, 6) for _ in range(per_pair)]
    return pd.DataFrame(rows, columns=["city", "pair", "event", "eligible"])


def test_block_bootstrap_matches_a_direct_loop():
    d = _frame(np.random.default_rng(1))
    b = A.Blocks(d)
    r = b.ratio(d, d.event & d.eligible, d.eligible)
    g = d[d.eligible].groupby("city").event.mean()
    assert r["num"] == (d.event & d.eligible).sum() and r["den"] == d.eligible.sum()
    assert r["city_mean"] == pytest.approx(g.mean())
    rng, cfg = np.random.default_rng(C.config()["bootstrap"]["seed"]), C.config()["bootstrap"]
    draws = {c: rng.integers(5, size=(cfg["replicates"], 5)) for c in b.pairs}
    means = []
    for k in range(300):                                  # the first replicates, resampled pair by pair
        shares = []
        for c, pairs in b.pairs.items():
            sample = pd.concat([d[d.pair == pairs[i]] for i in draws[c][k]])
            shares.append(sample[sample.eligible].event.mean())
        means.append(np.mean(shares))
    direct = [np.mean([(b.weight[c][k] @ np.array([(d.event & d.eligible)[d.pair == p].sum() for p in pairs]))
                       / (b.weight[c][k] @ np.array([d.eligible[d.pair == p].sum() for p in pairs]))
                       for c, pairs in b.pairs.items()]) for k in range(300)]
    np.testing.assert_allclose(means, direct)
    assert r["ci_low"] < r["city_mean"] < r["ci_high"]


def test_empty_denominator_is_no_estimate():
    d = _frame(np.random.default_rng(2))
    r = A.Blocks(d).ratio(d, np.zeros(len(d)), np.zeros(len(d)))
    assert r["den"] == 0 and np.isnan(r["city_mean"]) and np.isnan(r["ci_low"])
    some = d.city == "warsaw"
    r = A.Blocks(d).ratio(d, some, some)
    assert r["city_mean"] == 1.0 and len(r["cities_without_estimate"].split()) == 7


def _flights(rows):
    """Minimal position table: (path number, reference time, L2 passed, speed exceeded, tangential exceeded, zone)."""
    d = pd.DataFrame([{"city": "warsaw", "pair": "warsaw-p1", "wind_id": "W05", "variant": "V1", "status": "ok", "path_no": n,
                       "path_id": f"warsaw-p1-r{n}", "time_reference_s": t, "l2_pass_0p1": ok, "l2_pass_1": ok, "l2_pass_5": ok,
                       "spatial_violation": zone, "collision_free_arrival": True,
                       **{f"{k}_time_{g}_s": 0.0 for k in A.LIMIT_NAMES for g in A.tags()},
                       **{f"airspeed_time_{g}_s": float(fast) for g in A.tags()},
                       **{f"tangential_accel_time_{g}_s": float(jerk) for g in A.tags()},
                       **{f"rejected_{g}": fast or jerk or zone for g in A.tags()}}
                      for n, t, ok, fast, jerk, zone in rows])
    return d


def test_planner_takes_the_fastest_reference_that_passes_l2():
    d = _flights([(1, 60.0, False, False, False, False), (2, 70.0 + 4e-7, True, True, True, False),
                  (3, 70.0, True, False, True, True), (4, 75.0, True, False, True, False), (5, 80.0, True, False, False, False)])
    blocks = A.Blocks(d)
    cases, table = A.planner(d, blocks)
    c = cases[(cases.tolerance == "1")].set_index("rule")
    assert (c.chosen == "warsaw-p1-r2").all()             # the tie within 1e-6 s goes to the lower number
    assert c.loc["any", "alternative"] == "warsaw-p1-r5" and c.loc["any", "extra_time_s"] == pytest.approx(10.0)
    assert c.loc["without_tangential", "alternative"] == "warsaw-p1-r4"
    assert not c.loc["spatial", "rejected"]
    t = table[(table.variant == "V1") & (table.tolerance == "1") & (table.winds == "W05")].set_index("rule")
    assert t.loc["any", "chosen_rejected_by_l3"] == 1 and t.loc["spatial", "chosen_accepted_by_l3"] == 1


def test_planner_reports_cases_without_a_path():
    d = _flights([(n, 60.0 + n, False, False, True, False) for n in range(1, 7)])
    _, table = A.planner(d, A.Blocks(d))
    assert (table[table.winds == "W05"].no_path_passes_l2 == 1).all()


def test_l2_severity_counts_flights_by_the_required_airspeed():
    ratio = np.array([0.9, 1.05, 1.05, 1.35, 1.5, 1.8, 1.8, 1.7])
    bad = np.array([0, 0, 0, 0, 1, 1, 1, 0], bool)
    d = pd.DataFrame({"variant": "V1", "status": "ok", "wind_id": "D180", "path_id": "x", "l2_airspeed_ratio": ratio,
                      "l2_pass_0p1": ratio < 1.001, "spatial_violation": bad, "overlap": False, "saturation_time_s": 10 * ratio,
                      "tracking_error_max_m": ratio, "path_distance_max_m": ratio})
    d = pd.concat([d, d.assign(wind_id="W10"), d.assign(variant="V2")])         # neither is counted
    s = A.l2_severity(d)
    assert s.flights.tolist() == [1, 2, 1, 1, 3] and s.spatial.tolist() == [0, 0, 0, 1, 2]
    assert s.auc.iloc[0] == pytest.approx(1 - 1 / 12)            # of 3 x 4 pairs only (1.5, 1.7) is in the wrong order
    assert s.smallest_ratio_with_violation.iloc[0] == 1.5


def test_linear_loop_predicts_the_peak_of_a_flight(tmp_path, monkeypatch):
    """A flight that switches from +A to -A and is far from saturation reaches 1 + 2 o times the limit."""
    from closedloop import verify
    from uavwindsim import plan_reference, simulate
    monkeypatch.setattr(verify, "OUT", tmp_path)
    o = {r["axis"]: r for r in verify.loop()}
    assert o["horizontal"]["poles_real_max"] < 0
    cp = np.c_[np.linspace(0, 60, 10), np.zeros(10), np.full(10, 20.0)]      # too short to reach the speed limit
    ref = plan_reference(cp, np.zeros(3), limits=C.limits(), settings=C.mtsos_settings(0.5, "kinematic_only"))
    sim = simulate(ref, C.vehicle(), C.controller("true"), C.simulation(), true_wind_enu_mps=np.zeros(3))
    peak = np.abs(sim.acceleration_mps2[:, 0]).max() / C.limits().tangential_accel
    assert peak == pytest.approx(o["horizontal"]["switch_ratio"], rel=0.02)


def test_linear_loop_with_drag_follows_a_flight_in_a_wrong_wind():
    from closedloop import linear
    from closedloop.evaluate import limit_metrics
    from uavwindsim import plan_reference, simulate
    a = np.linspace(0, np.pi / 2, 12)
    cp = np.c_[80 * np.sin(a), 80 * (1 - np.cos(a)), 20 + 5 * a]
    forecast, true = np.array([6.0, 0, 0]), np.array([2.0, 3.0, 0])
    ref = plan_reference(cp, forecast, limits=C.limits(), settings=C.mtsos_settings(0.5, "kinematic_only"))
    sim = simulate(ref, C.vehicle(), C.controller("planned"), C.simulation(), true_wind_enu_mps=true)
    p = linear.predict(ref, true, forecast, C.simulation().dt_s)
    n = min(len(p["time_s"]), len(sim.time_s))
    assert not sim.saturated.any()
    assert np.abs(sim.position_m[:n] - (sim.ref_position_m[:n] - p["error_m"][:n])).max() < 0.03
    flown = limit_metrics(sim.velocity_mps, sim.acceleration_mps2, true, C.simulation().dt_s)
    guess = limit_metrics(p["velocity_mps"], p["acceleration_mps2"], true, C.simulation().dt_s)
    for name in ("airspeed", "tangential_accel", "normal_accel", "total_accel"):
        assert guess[f"{name}_ratio"] == pytest.approx(flown[f"{name}_ratio"], rel=0.03)


def test_moderate_and_group_sets_do_not_contain_the_forecast():
    sets = A.wind_sets()
    assert sets["nominal"] == ["W10"] and len(sets["other"]) == 12
    assert "W10" not in sets["speed"] + sets["direction"] + sets["moderate"]
    assert sorted(sets["speed"] + sets["direction"]) == sorted(sets["other"])


def test_roll_over_lists_distinct_flights_above_90_degrees():
    n = 4
    j = pd.DataFrame({"path_id": "p", "wind_id": ["a", "b", "c", "d"], "variant": "V1", "distinct": [True, True, True, False],
                      "l2_pass_0p1_l3": True, "tilt_max_deg_l3": 40.0, "tilt_max_deg_l4": [90.0, 95.0, 60.0, 120.0],
                      **{f"{c}_{lv}": np.zeros(n) for c in ("tracking_error_max_m", "path_distance_max_m", "signed_distance_min_m") for lv in ("l3", "l4")},
                      "termination_l3": "arrived", "termination_l4": "arrived", "altitude_min_m_l4": 5.0, "rotor_saturation_s": 1.0})
    assert A.roll_over(j).wind_id.tolist() == ["b"]
