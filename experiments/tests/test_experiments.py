"""Tests of the experiment code: winds, keys, evaluation, geometry cache, distances, resume."""
import json

import numpy as np
import pytest

from closedloop import config as C
from closedloop import evaluate as E
from closedloop import runner
from closedloop.geomcache import geometry_cache
from closedloop.geometry import curve_points, separation
from uavwindsim import MTSOSSettings, plan_reference, simulate
from uavwindsim.environment import VoxelMap
from uavwindsim.safety import SafetyLimits, check_trajectory


# ---------------------------------------------------------------------------- winds, matrix
def test_wind_vectors_and_meteorological_direction():
    w = C.winds()
    assert len(w) == 13
    np.testing.assert_allclose(w["W10"].enu, [10, 0, 0])
    np.testing.assert_allclose(w["D+090"].enu, [0, 10, 0], atol=1e-12)      # towards north
    np.testing.assert_allclose(w["D180"].enu, [-10, 0, 0], atol=1e-12)
    assert w["W10"].meteorological_deg == 270 and w["D+090"].meteorological_deg == 180
    assert w["W00"].meteorological_deg is None


def _fake_path(city="warsaw"):
    return {"path_id": f"{city}-p1-r1", "city": city, "pair": f"{city}-p1",
            "control_points_m": [[0, 0, 5], [1, 0, 5], [2, 0, 5], [3, 0, 5]]}


class _Env:
    def fingerprint(self):
        return "map"


def test_nominal_variants_share_one_trial_and_others_do_not():
    env, path = _Env(), _fake_path()
    keys = {}
    for wid, wind in C.winds().items():
        for v in runner.VARIANTS:
            profile, estimate = C.variant_winds(v, wind)
            ref = runner.reference_key(path, env, profile.enu)
            keys[wid, v] = runner.trial_key(ref, estimate.enu, wind.enu, "pointmass"), ref
    assert len({keys["W10", v][0] for v in runner.VARIANTS}) == 1
    assert len({k for k, _ in keys.values()}) == 1 + 12 * 3              # flights of one path
    assert len({r for _, r in keys.values()}) == 13                      # references of one path
    for wid in C.winds():
        assert keys[wid, "V1"][1] == keys[wid, "V2"][1]                  # V1 and V2: one reference


def test_key_depends_on_inputs_and_model():
    a = runner.trial_key("r", np.zeros(3), np.zeros(3), "pointmass")
    assert a != runner.trial_key("r", np.array([1e-9, 0, 0]), np.zeros(3), "pointmass")
    assert a != runner.trial_key("r", np.zeros(3), np.zeros(3), "sixdof")
    assert a != runner.trial_key("r", np.zeros(3), np.zeros(3), "pointmass", dt=0.001)


# ------------------------------------------------------------------------------ evaluation
def test_limit_metrics_on_known_motion():
    """Circle of radius 50 m at 15 m/s in a 10 m/s wind: a_n = 4.5 m/s2, peak airspeed 25 m/s."""
    t = np.arange(0, 2 * np.pi * 50 / 15, 0.01)
    phi = 15 / 50 * t
    v = 15 * np.column_stack((-np.sin(phi), np.cos(phi), 0 * phi))
    a = 4.5 * np.column_stack((-np.cos(phi), -np.sin(phi), 0 * phi))
    m = E.limit_metrics(v, a, np.array([10.0, 0, 0]), 0.01)
    assert m["airspeed_max"] == pytest.approx(25, abs=1e-3)
    assert m["normal_accel_max"] == pytest.approx(4.5) and m["tangential_accel_max"] < 1e-9
    assert m["any_limit_0p1"] and m["any_limit_5"] and m["normal_accel_time_0p1_s"] == 0
    # airspeed^2 = 325 + 300 sin(phi) > 400 for sin(phi) > 1/4
    share = (np.pi - 2 * np.arcsin(0.25)) / (2 * np.pi)
    assert m["airspeed_time_0p1_s"] == pytest.approx(share * t[-1], rel=0.01)


def test_decomposition_is_not_evaluated_near_rest():
    v = np.array([[0.4, 0, 0], [0.6, 0, 0]])
    a = np.array([[4.0, 0, 0], [0.0, 0, 0]])
    m = E.limit_metrics(v, a, np.zeros(3), 0.01)
    assert m["tangential_accel_max"] == 0 and m["total_accel_max"] == 4.0


def test_l2_airspeed_matches_dense_maximum(turn):
    w = np.array([-5.0, -3.0, 0.0])
    m = E.reference_check(turn, w, C.vehicle())
    s = turn.sample(np.linspace(0, turn.duration, 400001))
    dense = np.linalg.norm(s["velocity_mps"] - w, axis=1).max()
    assert dense - m["l2_airspeed_bound_mps"] <= m["l2_airspeed_max"] <= dense + 1e-6
    assert m["l2_any_limit_0p1"]
    same = E.reference_check(turn, turn.wind_enu_mps, C.vehicle())
    assert not same["l2_any_limit_0p1"] and same["wind_error_along_max_mps"] == 0


def test_path_distance_against_brute_force(turn):
    c = E.Curve(turn.spline, turn.path_length)
    q = turn.spline(np.linspace(0, 1, 40)) + np.random.default_rng(0).normal(0, 6, (40, 3))
    dense = turn.spline(np.linspace(0, 1, 200001))
    brute = np.array([np.linalg.norm(dense - x, axis=1).min() for x in q])
    np.testing.assert_allclose(c.distance(q), brute, atol=1e-3)


def test_flight_check_agrees_with_package_metrics(turn):
    env = VoxelMap.from_boxes([(100, 60, 0, 130, 100, 60)], domain_m=(300, 300, 100))
    sim = simulate(turn, C.vehicle(), C.controller("planned"), C.simulation(),
                   true_wind_enu_mps=np.array([-5.0, -3.0, 0.0]), environment=env)
    from uavwindsim import flight_metrics
    ours = E.flight_check(sim, turn, env, E.Curve(turn.spline, turn.path_length))
    ref = flight_metrics(sim, turn, env)
    assert ours["tracking_error_max_m"] == pytest.approx(ref["tracking_error_max_m"], abs=1e-12)
    assert ours["signed_distance_min_m"] == pytest.approx(ref["safety_min_distance_to_buildings_m"])
    assert ours["airspeed_max"] == pytest.approx(ref["limit_airspeed_max"])
    assert ours["airspeed_time_0p1_s"] == pytest.approx(ref["limit_airspeed_time_exceeded_s"])
    assert ours["path_distance_max_m"] <= ours["tracking_error_max_m"] + 1e-6


# -------------------------------------------------------------- distance inside voxel unions
def _cubes(cells, shape=(12, 12, 12)):
    occ = np.zeros(shape, dtype=bool)
    for c in cells:
        occ[tuple(c)] = True
    return VoxelMap.from_occupancy(occ, clearance_m=2.0, altitude_min=0.0)


def test_shared_face_of_two_cubes_is_inside_the_union():
    env = _cubes([(5, 5, 5), (6, 5, 5)])
    d = env.signed_distance(np.array([[6.0, 5.5, 5.5],      # centre of the shared face
                                      [5.5, 5.5, 5.5],      # cube centre
                                      [7.0, 5.5, 5.5],      # centre of an outer face
                                      [8.0, 5.5, 5.5],      # 1 m outside
                                      [6.0, 5.5, 5.75]]))
    np.testing.assert_allclose(d, [-0.5, -0.5, 0.0, 1.0, -0.25], atol=1e-12)


def test_signed_distance_of_random_union_against_brute_force():
    rng = np.random.default_rng(1)
    env = _cubes(np.argwhere(rng.random((12, 12, 12)) < 0.45))
    q = rng.uniform(1, 11, (400, 3))
    cells = np.stack(np.meshgrid(*[np.arange(-3, 16)] * 3, indexing="ij"), -1).reshape(-1, 3)
    solid = np.array([(c[2] < 0) or (np.all(c >= 0) and np.all(c < 12) and env.occupied[tuple(c)]) for c in cells])
    buildings = solid & (cells[:, 2] >= 0)
    gap = np.maximum(np.maximum(cells[None] - q[:, None], q[:, None] - cells[None] - 1), 0)
    dist = np.linalg.norm(gap, axis=2)
    inside = env.point_status(q)["in_obstacle"]
    brute = np.where(inside, -dist[:, ~solid].min(axis=1), dist[:, buildings].min(axis=1))
    np.testing.assert_allclose(env.signed_distance(q), brute, atol=1e-12)


def test_prohibited_zone_rule_and_tangency():
    env = _cubes([(5, 5, 5)], (16, 16, 16))
    i = np.argwhere(np.ones((16, 16, 16), dtype=bool))
    gap = np.maximum(np.maximum(5 - (i + 1), i - 6), 0)
    np.testing.assert_array_equal(env.prohibited.reshape(-1), np.linalg.norm(gap, axis=1) <= 2.0)
    # a flight at exactly the clearance, and one 0.5 cm inside, are no events; 2 cm inside is one
    x = np.column_stack((np.linspace(1, 11, 60), np.full(60, 5.5), np.zeros(60)))
    lim = SafetyLimits(vehicle_radius_m=0.5, clearance_m=2.0, altitude_min_m=0.0, altitude_max_m=16.0)
    for depth, count in ((0.0, 0), (0.005, 0), (0.02, 1)):
        x[:, 2] = 6 + 2.0 - depth
        assert len(check_trajectory(np.arange(60.), x, env, limits=lim).of_kind("clearance")) == count


# ------------------------------------------------------------------------------- caching
def test_geometry_cache_is_bit_identical(turn_points):
    kw = dict(settings=MTSOSSettings(max_arc_step_m=2.0, mode="kinematic_only"))
    winds = [np.array([10.0, 0, 0]), np.array([0, -10.0, 0]), np.zeros(3)]
    plain = [plan_reference(turn_points, w, **kw) for w in winds]
    with geometry_cache():
        fast = [plan_reference(turn_points, w, **kw) for w in winds]
    for a, b in zip(plain, fast):
        assert a.duration == b.duration
        for f in ("u_nodes", "s_nodes", "t_nodes", "speed_nodes", "accel_intervals"):
            np.testing.assert_array_equal(getattr(a, f), getattr(b, f))


def test_log_reader_ignores_an_interrupted_line(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps({"kind": "trial", "key": "a"}) + "\n" + '{"kind": "trial", "ke')
    assert [r["key"] for r in runner.read_log(f)] == ["a"]


# ------------------------------------------------------------------------------ geometry
def test_separation_of_shifted_lines():
    a = np.column_stack((np.linspace(0, 100, 101), np.zeros(101), np.zeros(101)))
    m, h = separation(a, a + [0, 7, 0])
    assert m == pytest.approx(7) and h == pytest.approx(7)


def test_curve_points_are_equally_spaced(turn_points):
    d = np.linalg.norm(np.diff(curve_points(turn_points, 1.0), axis=0), axis=1)
    assert d.max() < 1.001 and d.min() > 0.99
