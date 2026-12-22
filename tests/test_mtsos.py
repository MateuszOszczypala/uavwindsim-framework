import numpy as np
import pytest

from uavwindsim import KinematicLimits, MTSOSSettings, meteorological_wind, plan_reference
from uavwindsim.mtsos import load_solver, verify_vendored_solver
from uavwindsim.reference import ReferenceError


def test_vendored_solver_is_byte_identical():
    assert all(verify_vendored_solver().values())


@pytest.mark.parametrize("name, expected", [("W", [1, 0, 0]), ("N", [0, -1, 0]),
                                            ("E", [-1, 0, 0]), ("S", [0, 1, 0]),
                                            ("SW", [np.sqrt(.5), np.sqrt(.5), 0])])
def test_meteorological_wind_matches_solver(name, expected):
    w = meteorological_wind(name, 4.0)
    np.testing.assert_allclose(w, 4.0 * np.asarray(expected), atol=1e-12)
    if name in ("N", "E", "S", "W"):
        np.testing.assert_allclose(w, load_solver().meteorological_wind(name, 4.0), atol=1e-12)
    assert np.allclose(meteorological_wind("CALM", 0), 0)


@pytest.mark.parametrize("n", [4, 6, 10, 15])
def test_any_number_of_control_points(n):
    solver = load_solver()
    cp = np.column_stack((np.linspace(0, 100, n), np.zeros(n), np.full(n, 10.0)))
    spline = solver.make_spline(cp, solver.uniform_clamped_knots(n))
    np.testing.assert_allclose(spline(0.0), cp[0])
    np.testing.assert_allclose(spline(1.0), cp[-1])


def test_straight_path_matches_analytic_time(straight_reference):
    lim = KinematicLimits()
    solver = load_solver()
    expected, peak, _ = solver.straight_path_analytic_time(200.0, lim.airspeed_max,
                                                           lim.tangential_accel,
                                                           lim.tangential_accel)
    assert straight_reference.status == "KINEMATIC_ONLY"
    assert straight_reference.duration == pytest.approx(expected, rel=1e-4)


def test_reference_mode_needs_environment():
    cp = np.column_stack((np.linspace(0, 50, 5), np.zeros(5), np.full(5, 10.0)))
    with pytest.raises(ValueError):
        plan_reference(cp, np.zeros(3), settings=MTSOSSettings(mode="reference"))


def test_wind_at_or_above_airspeed_is_rejected():
    cp = np.column_stack((np.linspace(0, 50, 5), np.zeros(5), np.full(5, 10.0)))
    with pytest.raises((ValueError, ReferenceError)):
        plan_reference(cp, np.array([25.0, 0, 0]),
                       settings=MTSOSSettings(mode="kinematic_only", max_arc_step_m=1.0))
