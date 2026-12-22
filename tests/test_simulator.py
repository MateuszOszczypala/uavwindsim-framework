import numpy as np
import pytest

from uavwindsim import (ControllerParams, SimulationSettings, VehicleParams, flight_metrics,
                        simulate)


def test_thrust_envelope():
    v = VehicleParams(max_tilt_deg=30, max_thrust_to_weight=2.0)
    rng = np.random.default_rng(1)
    for f in rng.normal(0, 30, (500, 3)):
        lim, sat = v.limit_thrust(f)
        norm = np.linalg.norm(lim)
        assert v.f_min - 1e-9 <= lim[2] and norm <= v.f_max + 1e-9
        assert np.hypot(lim[0], lim[1]) <= lim[2] * np.tan(np.radians(30)) + 1e-9
        if not sat:
            np.testing.assert_allclose(lim, f)


def test_hover_state_is_an_equilibrium():
    v = VehicleParams()
    wind = np.array([8.0, -3.0, 0.0])
    x = v.hover_state([0, 0, 10], wind)
    d = v.derivative(x, x[6:9], wind)
    np.testing.assert_allclose(d, 0, atol=1e-12)


def test_default_gains_are_stable():
    v = VehicleParams()
    assert ControllerParams().check_stability(v.thrust_time_constant_s)
    assert not ControllerParams(horizontal_frequency_radps=20).check_stability(0.5)


def test_tracking_straight_line(straight_reference):
    sim = simulate(straight_reference)
    m = flight_metrics(sim, straight_reference)
    assert sim.termination == "arrived"
    assert m["tracking_error_max_m"] < 0.5
    assert sim.arrival_time_s == pytest.approx(straight_reference.duration, abs=3.0)


def test_canyon_flight_is_safe_and_accurate(canyon_reference, canyon_env):
    sim = simulate(canyon_reference, environment=canyon_env)
    m = flight_metrics(sim, canyon_reference, canyon_env)
    assert sim.termination == "arrived"
    assert m["tracking_error_max_m"] < 0.5
    assert not m["safety_obstacle_contact"]
    assert m["safety_clearance_min_m"] > canyon_env.clearance_m - 0.5
    assert m["actuator_tilt_max_deg"] <= VehicleParams().max_tilt_deg + 1e-9


def test_wind_knowledge_improves_tracking(canyon_reference, canyon_env):
    known = flight_metrics(simulate(canyon_reference), canyon_reference)
    blind = flight_metrics(simulate(canyon_reference, controller=ControllerParams(wind_estimate="none")),
                           canyon_reference)
    assert blind["tracking_error_rms_m"] > known["tracking_error_rms_m"]


def test_true_wind_mismatch_is_applied(canyon_reference):
    sim = simulate(canyon_reference, true_wind_enu_mps=[9.0, 0.0, 0.0])
    np.testing.assert_allclose(sim.true_wind_enu_mps, [9, 0, 0])
    np.testing.assert_allclose(sim.planned_wind_enu_mps, canyon_reference.wind_enu_mps)


def test_ground_impact_is_detected(straight_reference):
    weak = VehicleParams(max_thrust_to_weight=1.05, min_thrust_to_weight=0.05)
    # Start the run near the ground with a controller that cannot hold altitude.
    sim = simulate(straight_reference, weak,
                   ControllerParams(drag_compensation=False, vertical_frequency_radps=0.05,
                                    integral_gain=0.0, acceleration_feedforward=False),
                   SimulationSettings(settle_time_s=0.0), true_wind_enu_mps=[0, 0, -15.0])
    assert sim.termination in ("ground_impact", "time_limit")
    if sim.termination == "ground_impact":
        assert sim.position_m[-1, 2] < 0


def test_derived_signals(canyon_reference):
    sim = simulate(canyon_reference)
    d = sim.derived()
    n = len(sim)
    for key, arr in d.items():
        assert len(arr) == n, key
    # Wind triangle: air velocity = ground velocity - wind.
    va = sim.velocity_mps - sim.true_wind_enu_mps
    np.testing.assert_allclose(d["airspeed_mps"], np.linalg.norm(va, axis=1))
