import numpy as np
import pytest

from uavwindsim import ReferenceTrajectory, plan_reference
from uavwindsim.mtsos import load_solver


def test_canyon_reference_is_accepted(canyon_reference):
    assert canyon_reference.status == "ACCEPTED"
    assert 15 < canyon_reference.duration < 40
    assert canyon_reference.path_length == pytest.approx(313.77, abs=0.05)


def test_sampling_matches_locked_solver(canyon_reference, canyon_scenario):
    ref = canyon_reference
    solver = load_solver()
    res = solver.MTSOSResult(ref.status, ref.reason, ref.duration, ref.path_length, ref.u_nodes,
                             ref.s_nodes, None, ref.t_nodes, ref.speed_nodes, ref.speed_nodes ** 2,
                             ref.accel_intervals)
    t = np.r_[0.0, np.sort(np.random.default_rng(0).uniform(0, ref.duration, 60)), ref.duration]
    locked = solver.sample_time_trajectory(res, ref.control_points, t, ref.wind_enu_mps,
                                           knots=ref.knots,
                                           settings=canyon_scenario.mtsos.to_solver())
    mine = ref.sample(t)
    np.testing.assert_allclose(mine["position_m"], locked["position_m"], atol=1e-8)
    np.testing.assert_allclose(mine["velocity_mps"], locked["ground_velocity_mps"], atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(mine["acceleration_mps2"], axis=1),
                               locked["total_accel_mps2"], atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(mine["air_velocity_mps"], axis=1),
                               locked["airspeed_mps"], atol=1e-9)


def test_reference_respects_kinematic_limits(canyon_reference):
    ref = canyon_reference
    lim = ref.limits
    s = ref.sample(np.linspace(0, ref.duration, 4001))
    rel = 1 + 1e-6
    assert np.linalg.norm(s["air_velocity_mps"], axis=1).max() <= lim.airspeed_max * rel
    assert np.linalg.norm(s["acceleration_mps2"], axis=1).max() <= lim.total_accel * rel
    assert np.abs(s["tangential_accel_mps2"]).max() <= lim.tangential_accel * rel
    assert s["velocity_mps"][:, 2].max() <= lim.climb_speed * rel
    assert -s["velocity_mps"][:, 2].min() <= lim.descent_speed * rel


def test_velocity_and_acceleration_are_consistent(canyon_reference):
    ref = canyon_reference
    dt = 1e-3
    t = np.arange(0, ref.duration, dt)
    s = ref.sample(t)
    v_fd = np.diff(s["position_m"], axis=0) / dt
    v_mid = 0.5 * (s["velocity_mps"][1:] + s["velocity_mps"][:-1])
    assert np.abs(v_fd - v_mid).max() < 1e-3


def test_after_end_rests_at_goal(canyon_reference):
    s = canyon_reference.sample(np.array([canyon_reference.duration + 5.0]))
    np.testing.assert_allclose(s["position_m"][0], canyon_reference.goal)
    assert np.all(s["velocity_mps"] == 0)


def test_save_load_roundtrip(canyon_reference, tmp_path):
    canyon_reference.save(tmp_path / "ref.npz")
    back = ReferenceTrajectory.load(tmp_path / "ref.npz")
    t = np.linspace(0, canyon_reference.duration, 50)
    np.testing.assert_allclose(back.sample(t)["position_m"], canyon_reference.sample(t)["position_m"])
    assert back.status == canyon_reference.status


def test_cache_is_reused(canyon_scenario, canyon_env, tmp_path):
    kwargs = dict(limits=canyon_scenario.limits, settings=canyon_scenario.mtsos,
                  environment=canyon_env, cache_dir=tmp_path)
    plan_reference(canyon_scenario.control_points, canyon_scenario.wind_enu_mps, **kwargs)
    files = list(tmp_path.glob("mtsos_*.npz"))
    assert len(files) == 1
    mtime = files[0].stat().st_mtime_ns
    plan_reference(canyon_scenario.control_points, canyon_scenario.wind_enu_mps, **kwargs)
    assert files[0].stat().st_mtime_ns == mtime
